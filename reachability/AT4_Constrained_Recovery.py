"""Fixed-clock, trust-region spline proposals for AT4.

Bounded sparse trust-region least squares proposes joint control updates
against derivative hull and task-space residuals. The nonlinear merit is
evaluated after every step. Nothing here replaces AT4's independent dense certification.
"""
import math
import time

import numpy as np
from scipy.interpolate import BSpline, BPoly, CubicHermiteSpline, CubicSpline
from scipy.optimize import least_squares
from scipy.sparse import bsr_matrix, csr_matrix, diags, eye, kron, vstack
from scipy.spatial.transform import Rotation, Slerp

from Compute_Backend import get_backend, optimizer_fk_batch


def derivative_control_matrix(knots, degree, order):
    """Map spline control coefficients to the order-th derivative hull."""
    knots = np.asarray(knots, float)
    count = len(knots)-degree-1
    matrix = eye(count, format="csr")
    for _ in range(order):
        denom = knots[degree+1:degree+count] - knots[1:count]
        if np.any(denom <= 0):
            raise ValueError("Invalid spline derivative knot spacing")
        difference = diags([-degree/denom, degree/denom], [0, 1],
                           shape=(count-1, count), format="csr")
        matrix = difference @ matrix
        knots = knots[1:-1]
        degree -= 1
        count -= 1
    return matrix


def _block_jacobian(basis, local):
    """Chain a per-sample FK Jacobian through sparse spline control weights."""
    basis = csr_matrix(basis)
    rows = np.repeat(np.arange(basis.shape[0]), np.diff(basis.indptr))
    blocks = local[rows]*basis.data[:, None, None]
    return bsr_matrix((blocks, basis.indices, basis.indptr),
        shape=(basis.shape[0]*local.shape[1], basis.shape[1]*local.shape[2])).tocsr()


def _linear_step(residual, jac, coeff, low, high, radius, deadline):
    """Sparse bounded TRF/LSMR step; no HiGHS simplex basis or crossover.

    A weighted hinge penalizes normalized constraint violations, with an
    interior target for numerical margin. This is only a proposal: the
    original nonlinear max-violation merit and independent certification
    still govern acceptance. Joint control bounds remain hard.
    """
    n=coeff.size
    lower=np.maximum(np.tile(low,len(coeff))-coeff.ravel(),-radius)
    upper=np.minimum(np.tile(high,len(coeff))-coeff.ravel(),radius)
    if (not np.isfinite(residual).all() or not np.isfinite(jac.data).all()
            or np.any(lower>=upper)):
        return None
    excess=np.maximum(np.abs(residual)-1.,0.)
    weights=1.+4.*excess/max(1.,float(excess.max()))
    regularization=1e-3/max(radius,1e-8)
    I=eye(n,format="csr")*regularization
    best={}
    def evaluate(x, with_jac=False):
        if time.monotonic()>=deadline:
            raise TimeoutError("AT4 sparse trust-region step budget")
        r=residual+jac@x
        if with_jac:
            return vstack([jac.multiply((weights*(np.abs(r)>.90))[:,None]),I],format="csr")
        violation=np.maximum(np.abs(r)-1.,0.)
        score=float(violation.max()+.02*violation.mean())
        if score<best.get("score",np.inf):
            best.update(score=score,x=x.copy())
        return np.r_[weights*np.sign(r)*np.maximum(np.abs(r)-.90,0.),regularization*x]
    try:
        fit=least_squares(evaluate,np.clip(np.zeros(n),lower,upper),
            jac=lambda x:evaluate(x,True),bounds=(lower,upper),
            method="trf",tr_solver="lsmr",tr_options={"maxiter":min(n,100)},
            max_nfev=18,ftol=1e-6,xtol=1e-7,gtol=1e-7)
        if not np.isfinite(fit.x).all():
            return None
    except (TimeoutError,ValueError,np.linalg.LinAlgError):
        pass
    step=best.get("x")
    if step is None or not np.isfinite(step).all() or np.any(step<lower) or np.any(step>upper):
        return None
    return step.reshape(coeff.shape)


def warp_clock(times, fraction):
    """Small smooth arrival-time redistribution at unchanged group duration.

    With |fraction| <= .03, dt_new/dt is in [.97,1.03]. No source
    point is reordered or removed. Actual cruise is still certified.
    """
    times=np.asarray(times,float)
    if (times.ndim!=1 or len(times)<2 or not np.isfinite(times).all()
            or times[0]!=0 or np.any(np.diff(times)<=0)
            or abs(fraction)>.03):
        raise ValueError("Invalid AT4 source clock redistribution")
    duration=times[-1]
    result=times+fraction*duration/np.pi*np.sin(np.pi*times/duration)
    result[0],result[-1]=0.,duration
    return result


def _side_spatial_targets(grid, anchors, xyz, rotations, hits, distances, points, velocity, offset):
    """Match AT4's edge-local spatial progress, with immutable timed witnesses.

    Return target geometry and derivatives with respect to the actual TCP.
    Only the moving-side axial recovery uses this proposal objective.
    """
    edge_index=np.clip(np.searchsorted(anchors,grid,side="right")-1,0,len(anchors)-2)
    a,b=edge_index,edge_index+1
    edge=xyz[b]-xyz[a]
    norm=np.einsum("ni,ni->n",edge,edge)
    relative=points-offset-grid[:,None]*velocity
    raw=np.einsum("ni,ni->n",relative-xyz[a],edge)/norm
    phase=np.clip(raw,0.,1.)
    phase_jac=edge/norm[:,None]
    phase_jac[(raw<=0.)|(raw>=1.)]=0.
    # Every original source has its own exact time and target; do not let
    # nearest-edge projection hide a displaced source witness.
    indices=np.searchsorted(grid,anchors)
    phase[indices[:-1]]=0.
    phase[indices[-1]]=1.
    phase_jac[indices]=0.
    base=rotations[a]
    delta=(base.inv()*rotations[b]).as_rotvec()
    axis=(base*Rotation.from_rotvec(phase[:,None]*delta)).as_matrix()[:,:,2]
    axis_derivative=np.cross(base.apply(delta),axis)
    hit_edge=hits[b]-hits[a]
    distance_edge=distances[b]-distances[a]
    p=xyz[a]+phase[:,None]*edge+offset+grid[:,None]*velocity
    aim=hits[a]+phase[:,None]*hit_edge+offset+grid[:,None]*velocity
    distance=distances[a]+phase*distance_edge
    return p,axis,aim,distance,phase_jac,edge,axis_derivative,hit_edge,distance_edge


def constrained_spline_candidates(ts, targets, seed, model, limits, velocity,
                                  offset, speed, stop, log, deadline, *,
                                  source_times=None, surface=None, axial=False, adaptive_speed_cap=None, spatial_side=False, warm_start=None):
    """Optimize all joints against paint pose, original aim and relative speed.

    The source clock is immutable. Evaluate every source knot, intermediate
    points, and exact endpoint constraints. Joint positions/derivatives use
    spline control hulls; the speed Jacobian includes curvature of FK.
    """
    ts = np.asarray(ts, float)
    seed = np.asarray(seed, float)
    if len(ts)<4 or len(ts)>1500 or ts[-1]<=0 or speed<=0:
        return
    duration = ts[-1]
    if adaptive_speed_cap is not None and (not np.isfinite(adaptive_speed_cap)
            or not 0<speed<=adaptive_speed_cap<=.350):
        return
    anchors = ts if source_times is None else np.asarray(source_times, float)
    if len(anchors)<2 or anchors[0]!=0 or abs(anchors[-1]-duration)>1e-10:
        return
    if spatial_side and (not axial or adaptive_speed_cap is None or surface is None
            or len(anchors)!=len(ts) or not np.array_equal(anchors,ts)):
        raise ValueError("Spatial side recovery requires original timed axial surface witnesses")
    # Neither the optimizer's grid nor its knots replace original witnesses.
    grid = np.unique(np.r_[ts, anchors, np.linspace(0.,duration,
                         min(1200,max(40,math.ceil(duration/.008)+1)))])
    if spatial_side:
        grid=np.unique(np.r_[grid,anchors[:-1]+.25*np.diff(anchors),
            anchors[:-1]+.5*np.diff(anchors),anchors[:-1]+.75*np.diff(anchors)])
    if spatial_side and warm_start is not None:
        if warm_start.x[0]!=0. or warm_start.x[-1]!=duration:
            raise ValueError("Moving side warm start must retain the conveyor window")
        grid=np.unique(np.r_[grid,warm_start.x])
    if len(grid)>3000:
        return
    xyz = np.asarray([p for p,_ in targets], float)
    rotations = np.asarray([r for _,r in targets], float)
    target_p = np.column_stack([np.interp(grid,ts,xyz[:,j]) for j in range(3)])
    target_r = Slerp(ts,Rotation.from_matrix(rotations))(grid).as_matrix()
    seed_grid = np.column_stack([np.interp(grid,ts,seed[:,j]) for j in range(7)])
    low, high = model.lower+1e-9, model.upper-1e-9
    velocity, offset = np.asarray(velocity,float),np.asarray(offset,float)
    if surface is not None:
        hits, distance = map(np.asarray, surface)
        if hits.shape != (len(anchors),3) or distance.shape != (len(anchors),):
            raise ValueError("Invalid AT4 surface optimization metadata")
        aim = np.column_stack([np.interp(grid,anchors,hits[:,j]) for j in range(3)])
        aim += offset+grid[:,None]*velocity
        distance = np.interp(grid,anchors,distance)
    if spatial_side:
        relative_xyz=xyz-offset-ts[:,None]*velocity
        if np.any(np.linalg.norm(np.diff(relative_xyz,axis=0),axis=1)<1e-8):
            return
        source_rotations=Rotation.from_matrix(rotations)
        source_distances=np.asarray(surface[1],float)
        source_hits=np.asarray(surface[0],float)
    backend = get_backend()
    prior = None
    counts = list(dict.fromkeys(min(150,max(5,math.ceil(duration/s)+3))
                               for s in (.10,.055,.030,.018)))
    # Tight component tolerances fit within the existing Euclidean pose and
    # angle corridors. Final certification uses the original actual predicates.
    pos_scale=np.full((len(grid),1),.00020)
    pos_scale[[0,-1]]=.000002
    rot_scale=np.full((len(grid),1),.003)
    rot_scale[[0,-1]]=.00005
    if spatial_side:
        source_grid=np.searchsorted(grid,anchors)
        pos_scale[source_grid]=.00002
        rot_scale[source_grid]=.0002
        pos_scale[[0,-1]]=.000002
        rot_scale[[0,-1]]=.00005
    if adaptive_speed_cap is not None and len(ts)<=512:
        # Begin with the existing nonuniform source clock: a cubic basis with
        # the original knots can represent the dynamically feasible seed
        # exactly. Uniform resampling alone loses short, high-curvature edges.
        # Subsequent midpoints improve the geometry without moving a witness.
        midpoint=(ts[:-1]+ts[1:])*.5
        break_sets=[ts,np.sort(np.r_[ts,midpoint[np.diff(ts)>.025]]),
                    np.linspace(0.,duration,counts[-1]-2)]
        seed_grid=CubicSpline(ts,seed,axis=0)(grid)
        if spatial_side and warm_start is not None:
            # Reuse already repaired guide geometry instead of restarting
            # from the coarse AT2 witnesses and losing intermediate work.
            seed_grid=warm_start(grid)
            warm_breaks=np.unique(np.r_[ts,warm_start.x])
            if len(warm_breaks)<=512:
                break_sets.insert(0,warm_breaks)
    else:
        break_sets=[np.linspace(0.,duration,count-2) for count in counts]
    for stage,breaks in enumerate(break_sets):
        count=len(breaks)+2
        stop()
        if time.monotonic()>=deadline:
            return
        stage_deadline=min(deadline,time.monotonic()+max(4.,(deadline-time.monotonic())/(len(break_sets)-stage)))
        knots=np.r_[[0.]*4,breaks[1:-1],[duration]*4]
        basis=BSpline(knots,np.eye(count),3)
        B=csr_matrix(basis(grid)); D=csr_matrix(basis(grid,1))
        initial=seed_grid if prior is None else prior(grid)
        coeff=np.clip(np.linalg.lstsq(B.toarray(),initial,rcond=None)[0],low,high)
        dynamic=[]
        for order,limit in enumerate(limits,1):
            limit=np.asarray(limit,float)
            if not np.isfinite(limit).any(): continue
            C=derivative_control_matrix(knots,3,order)
            J=kron(C,eye(7),format="csr")
            scales=np.tile(limit*.98,C.shape[0])
            mask=np.isfinite(scales)
            dynamic.append((J[mask].multiply((1./scales[mask])[:,None]).tocsr()))
        def evaluate(c, with_jac):
            stop()
            q=B@c; qd=D@c
            p,r,jp,jr=optimizer_fk_batch(model,q,backend,stop,full_orientation=True)
            vp=np.einsum("nij,nj->ni",jp,qd)-velocity
            norm=np.linalg.norm(vp,axis=1)
            desired_p,desired_axis=target_p,target_r[:,:,2]
            desired_aim,desired_distance=(aim,distance) if surface is not None else (None,None)
            position_jac=jp
            orientation_jac=jr[:,[2,5,8],:] if axial else jr
            if spatial_side:
                (desired_p,desired_axis,desired_aim,desired_distance,phase_jac,
                 edge,axis_derivative,hit_edge,distance_edge)=_side_spatial_targets(
                    grid,anchors,relative_xyz,source_rotations,source_hits,source_distances,p,velocity,offset)
                phase_q=np.einsum("ni,nij->nj",phase_jac,jp)
                position_jac=jp-edge[:,:,None]*phase_q[:,None,:]
                orientation_jac=orientation_jac-axis_derivative[:,:,None]*phase_q[:,None,:]
            orientation=(r[:,:,2]-desired_axis) if axial else (r-target_r).reshape(-1,9)
            speed_scale=.04*speed if adaptive_speed_cap is None else .04*adaptive_speed_cap
            speed_residual=(norm-speed)/speed_scale if adaptive_speed_cap is None else np.maximum(norm-adaptive_speed_cap*.98,0.)/speed_scale
            speed_active=np.ones_like(norm) if adaptive_speed_cap is None else (norm>adaptive_speed_cap*.98).astype(float)
            residues=[((p-desired_p)/pos_scale).ravel(),
                      (orientation/rot_scale).ravel(),
                      speed_residual]
            jacobians=[]
            if with_jac:
                jacobians.extend([_block_jacobian(B,position_jac/pos_scale[:,:,None]),
                    _block_jacobian(B,orientation_jac/rot_scale[:,:,None])])
                # For translational FK, the directional derivative of J
                # along qdot equals d(J qdot)/dq (symmetric Hessians).
                h=1e-5/max(1.,float(np.max(np.abs(qd))))
                _,_,jp_plus,_=optimizer_fk_batch(model,q+h*qd,backend,stop)
                _,_,jp_minus,_=optimizer_fk_batch(model,q-h*qd,backend,stop)
                jdot=(jp_plus-jp_minus)/(2*h)
                direction=vp/np.maximum(norm,1e-10)[:,None]
                local_q=np.einsum("ni,nij->nj",direction,jdot)[:,None,:]/speed_scale*speed_active[:,None,None]
                local_v=np.einsum("ni,nij->nj",direction,jp)[:,None,:]/speed_scale*speed_active[:,None,None]
                jacobians.append(_block_jacobian(B,local_q)+_block_jacobian(D,local_v))
            if surface is not None:
                residues.append(((p+desired_distance[:,None]*r[:,:,2]-desired_aim)/.00005).ravel())
                if with_jac:
                    ja=jr.reshape(-1,3,3,7)[:,:,2,:]
                    aim_jac=jp+desired_distance[:,None,None]*ja
                    if spatial_side:
                        aim_jac+=(distance_edge[:,None]*r[:,:,2]-hit_edge)[:,:,None]*phase_q[:,None,:]
                    jacobians.append(_block_jacobian(B,aim_jac/.00005))
            for J in dynamic:
                residues.append(J@c.ravel())
                if with_jac: jacobians.append(J)
            return np.concatenate(residues), vstack(jacobians,format="csr") if with_jac else None
        def merit(r):
            excess=np.maximum(np.abs(r)-1.,0.)
            return float(excess.max()+.02*np.mean(excess))
        r,_=evaluate(coeff,False)
        score=merit(r)
        radius=.20
        log(f"[AT4 CONSTRAINED] global fixed-time spline, {count} controls, {backend.name}, sparse TRF/LSMR; initial violation {score:.3g}")
        for iteration in range(24):
            stop()
            if time.monotonic()>=stage_deadline or radius<.0003 or score<1e-6:
                break
            r,J=evaluate(coeff,True)
            step=_linear_step(r,J,coeff,low,high,radius,stage_deadline)
            if step is None: break
            trial=coeff+step
            actual,_=evaluate(trial,False)
            candidate_score=merit(actual)
            if candidate_score<score-1e-7:
                coeff,score=trial,candidate_score
                radius=min(.35,radius*1.35)
            else:
                radius*=.5
        prior=BSpline(knots,coeff,3)
        log(f"[AT4 CONSTRAINED] remaining normalized violation {score:.3g}; independent certification")
        # Convert the same C2 cubic, not a new fit at tiny source intervals.
        yield BPoly.from_power_basis(CubicHermiteSpline(breaks,prior(breaks),prior(breaks,1)))
