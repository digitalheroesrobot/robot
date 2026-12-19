"""Bounded, acceleration-aware joint configuration optimization for stationary painting.

Numerical hypotheses are never execution certificates. The caller must validate
the exact retimed spline, source geometry and live planning scene.
"""
import time
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix, kron, eye, vstack
from scipy.spatial.transform import Rotation
from Painting_Timing import PlanRejected
from Waypoint_Alternatives import pose_geometry, valid_replacement, axial_roll_deg


def optimize_configurations(model, targets, poses, seed, constraints, velocity,
                            acceleration, speed, tilt_deg, roll_limit,
                            stop=lambda: None, budget=20.):
    """Optimize a whole stroke, not independent IK solutions.

    For surface targets retain the selected standoff and original hit point.
    For hole/pose-only targets retain the selected TCP and spray axis.
    Cubic B-spline coefficients are bounded by live joint limits. Acceleration
    and velocity residuals are evaluated at nominal cruise speed; the exact
    controller's ramped trajectory is separately checked by Painting_Timing.
    """
    deadline=time.monotonic()+budget
    poses=np.asarray(poses,float)
    seed=np.asarray(seed,float)
    n=len(targets)
    if n<4 or seed.shape!=(n,7):
        raise PlanRejected("Too few distinct source configurations for smoothing")
    spacing=np.linalg.norm(np.diff(poses[:,:3],axis=0),axis=1)
    if min(spacing)<1e-8:
        raise PlanRejected("Degenerate TCP segment in dynamics optimization")
    t=np.r_[0.,np.cumsum(spacing)/speed]
    selected_r=Rotation.from_quat(poses[:,3:]).as_matrix()
    original_r=np.array([Rotation.from_quat([x.qx,x.qy,x.qz,x.qw]).as_matrix() for x in targets])
    hits=poses[:,:3].copy()
    distance=np.zeros(n)
    valid_surface=np.zeros(n,dtype=bool)
    for i,target in enumerate(targets):
        constraint=constraints.get(target.row_index)
        if constraint is None:
            continue
        hit,_=pose_geometry(target,constraint)
        d=float(np.dot(hit-poses[i,:3],selected_r[i,:,2]))
        if not constraint.minimum_m-1e-6<=d<=constraint.maximum_m+1e-6:
            raise PlanRejected("Selected standoff is outside approved range")
        distance[i]=np.clip(d,constraint.minimum_m,constraint.maximum_m)
        hits[i]=hit
        valid_surface[i]=True
    # About 100 ms between knots; do not overfit the discontinuous IK samples.
    count=min(n,max(4,int(np.ceil(t[-1]/.10))+3),70)
    knots=np.r_[[0.]*4,np.linspace(0,t[-1],count-2)[1:-1],[t[-1]]*4]
    basis=BSpline(knots,np.eye(count),3)
    B=basis(t)
    grid=np.unique(np.r_[t,np.linspace(0,t[-1],max(4,count*4))])
    D=basis(grid,1); A=basis(grid,2)
    ref=selected_r[:,:,2]
    axis0=original_r[:,:,2]
    max_cos=np.cos(np.radians(tilt_deg))
    lo=model.lower+1e-7; hi=model.upper-1e-7
    c=np.clip(np.linalg.lstsq(B,seed,rcond=None)[0],lo,hi)
    # Sparse analytic Jacobian: only local spline control points affect each pose.
    Jv=kron(csr_matrix(D),eye(7),format="csr")
    Ja=kron(csr_matrix(A),eye(7),format="csr")
    Jr=kron(csr_matrix(B),eye(7),format="csr")*.03
    vscale=np.tile(velocity,len(grid)); ascale=np.tile(acceleration,len(grid))
    cache={}
    def evaluate(flat):
        stop()
        if time.monotonic()>deadline:
            raise TimeoutError("Acceleration optimization budget exhausted")
        if 'x' in cache and np.array_equal(flat,cache['x']):
            return cache['r'],cache['j']
        coeff=flat.reshape(count,7)
        q=B@coeff
        fk=[model.fk(x) for x in q]
        p=np.array([x[0] for x in fk]); axis=np.array([x[1][:,2] for x in fk])
        jp=np.array([x[2] for x in fk]); ja=np.array([x[3] for x in fk])
        aim=(p+distance[:,None]*axis-hits)/.000025
        j_aim=(jp+distance[:,None,None]*ja)/.000025
        # Exact spray direction where there is no recorded surface. Otherwise
        # allow the approved tilt cone and prefer the existing direction.
        weight=np.where(valid_surface,2.,20000.)
        axis_error=(axis-ref)*weight[:,None]
        j_axis=ja*weight[:,None,None]
        tilt_error=max_cos-np.sum(axis0*axis,axis=1)
        active=valid_surface & (tilt_error>0)
        cone=np.where(active,tilt_error*20000.,0.)
        j_cone=-np.einsum('ni,nij->nj',axis0,ja)*active[:,None]*20000.
        j_pose=np.concatenate((j_aim,j_axis,j_cone[:,None,:]),axis=1)
        j_pose=csr_matrix(np.einsum('nkj,nc->nkcj',j_pose,B).reshape(n*7,count*7))
        v=(D@coeff).ravel()/vscale
        a=(A@coeff).ravel()/ascale
        # Penalize deviations before the hard bound to leave ramp headroom.
        # Residual goes to zero below 80% of the limit.
        def excess(x): return np.sign(x)*np.maximum(np.abs(x)-.8,0.)
        rv=10*excess(v); ra=20*excess(a)
        jv=Jv.multiply((10*(np.abs(v)>.8)/vscale)[:,None])
        jac=Ja.multiply((20*(np.abs(a)>.8)/ascale)[:,None])
        r=np.r_[np.column_stack((aim,axis_error,cone)).ravel(),rv,ra,((q-seed)*.03).ravel()]
        j=vstack((j_pose,jv,jac,Jr),format='csr')
        cache.update(x=flat.copy(),r=r,j=j)
        return r,j
    fit=least_squares(lambda x:evaluate(x)[0],c.ravel(),jac=lambda x:evaluate(x)[1],
                      bounds=(np.tile(lo,count),np.tile(hi,count)),
                      max_nfev=60,ftol=1e-6,xtol=1e-7,gtol=1e-6)
    q=B@fit.x.reshape(count,7)
    corrected=[]
    for i,(target,joints) in enumerate(zip(targets,q)):
        p,r,_,_=model.fk(joints)
        if valid_surface[i]:
            if valid_replacement(model,joints,distance[i],hits[i],original_r[i],
                                 constraints[target.row_index],tilt_deg) is None:
                raise PlanRejected(f"Optimized waypoint {target.row_index}: surface or tilt constraint")
        elif (np.linalg.norm(p-poses[i,:3])>1e-5 or
              np.linalg.norm(r[:,2]-ref[i])>1e-4):
            raise PlanRejected(f"Optimized waypoint {target.row_index}: original TCP/spray axis")
        if abs(axial_roll_deg(original_r[i],r))>roll_limit+1e-6:
            raise PlanRejected(f"Optimized waypoint {target.row_index}: approved roll limit")
        corrected.append([*p,*Rotation.from_matrix(r).as_quat()])
    return q,np.asarray(corrected),distance
