"""Surface-constrained joint optimization with hard source-hit/tilt constraints.

Numerical recovery only: every candidate requires original surface edge checks,
exact controller re-timing and live MoveIt collision/approach certification.
"""
import time
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from Waypoint_Alternatives import (pose_geometry, valid_replacement, axial_roll_deg,
                                   MAX_FIXED_X_TILT_DEG, AIM_TOL_M)
from Painting_Timing import PlanRejected
from Compute_Backend import get_backend, optimizer_fk_batch


def corner_weights(xyz):
    """Mark interior sharp turns; endpoints and all hit targets stay fixed."""
    xyz=np.asarray(xyz,float)
    weights=np.zeros(len(xyz))
    edges=np.diff(xyz,axis=0)
    length=np.linalg.norm(edges,axis=1)
    if len(xyz)>2:
        cosine=np.sum(edges[:-1]*edges[1:],axis=1)/np.maximum(length[:-1]*length[1:],1e-12)
        angles=np.degrees(np.arccos(np.clip(cosine,-1.,1.)))
        weights[1:-1]=np.clip((angles-20.)/100.,0.,1.)
    return weights


def integrated_surface_candidates(model,targets,poses,seed,constraints,velocity,acceleration,
                                  tilt_deg,roll_limit,stop=lambda:None,*,budget=15.,log=lambda _:None, frozen_suffix=0):
    """Optimize q, with FK defining nozzle position, tilt and roll simultaneously.

    Standoff selected by the previously validated geometry is retained. Exact
    source-hit equality and tilt/roll restrictions constrain each source knot.
    Chord-dependent speed/acceleration metrics are iteratively reweighted;
    they are ranking objectives, NOT substitutes for polynomial certification.
    """
    poses=np.asarray(poses,float); seed=np.asarray(seed,float); n=len(targets)
    if (n<2 or n>80 or seed.shape!=(n,7) or poses.shape!=(n,7)
            or not np.isfinite(seed).all() or not np.isfinite(poses).all()
            or not 0<=tilt_deg<=MAX_FIXED_X_TILT_DEG or not 0<=roll_limit<=180.
            or any(t.row_index not in constraints for t in targets)):
        return
    if not isinstance(frozen_suffix,int) or not 0<=frozen_suffix<n:
        return
    free=n-frozen_suffix
    v=np.asarray(velocity,float); a=np.asarray(acceleration,float)
    if any(x.shape!=(7,) or np.any(x<=0) or not np.isfinite(x).all() for x in (v,a)):
        return
    source=[pose_geometry(t,constraints[t.row_index]) for t in targets]
    hits=np.asarray([x[0] for x in source]); original=np.asarray([x[1] for x in source])
    selected=Rotation.from_quat(poses[:,3:]).as_matrix()
    distance=np.einsum("ij,ij->i",hits-poses[:,:3],selected[:,:,2])
    for i,t in enumerate(targets):
        c=constraints[t.row_index]
        if not c.minimum_m-AIM_TOL_M<=distance[i]<=c.maximum_m+AIM_TOL_M:
            return
        distance[i]=np.clip(distance[i],c.minimum_m,c.maximum_m)
    lo=np.tile(model.lower,n); hi=np.tile(model.upper,n)
    if frozen_suffix:
        tail=seed[free:].ravel()
        if np.any(tail<lo[free*7:]) or np.any(tail>hi[free*7:]):
            return
        lo[free*7:]=tail
        hi[free*7:]=tail
    x=np.clip(seed.ravel(),lo,hi)
    axis0=original[:,:,2]; cos_limit=np.cos(np.radians(tilt_deg))
    cos_roll=np.cos(np.radians(roll_limit))
    weights=corner_weights(poses[:,:3])
    # Also detect corners in ORIGINAL recorded TCP poses; correction may have
    # masked or created a bend. No hit moves are permitted even at these rows.
    weights=np.maximum(weights,corner_weights(np.array([[t.x,t.y,t.z] for t in targets])))
    deadline=time.monotonic()+budget
    seen=[]
    backend=get_backend()
    for trial,corner_gain in enumerate((.2,1.,4.)):
        stop()
        if time.monotonic()>=deadline:
            break
        trial_deadline=time.monotonic()+(deadline-time.monotonic())/(3-trial)
        # Recompute the actual FK TCP arc length after each optimization.
        p0,_,_,_=optimizer_fk_batch(model,x.reshape(n,7),backend,stop)
        dt=np.maximum(np.linalg.norm(np.diff(p0,axis=0),axis=1)/.10,1e-3)
        D=np.diff(np.eye(n),axis=0)/dt[:,None]
        A=np.diff(D,axis=0)/(.5*(dt[:-1]+dt[1:]))[:,None]
        C=np.diff(np.eye(n),n=2,axis=0)
        cache={}
        def evaluate(flat):
            stop()
            if time.monotonic()>trial_deadline:
                raise TimeoutError("integrated surface budget")
            if 'x' not in cache or not np.array_equal(cache['x'],flat):
                q=flat.reshape(n,7)
                p,r,jp,ja=optimizer_fk_batch(model,q,backend,stop)
                cache.update(x=flat.copy(),q=q,p=p,r=r,jp=jp,ja=ja)
            return cache
        def block(values):
            out=np.zeros((n*values.shape[1],n*7))
            for i,b in enumerate(values):
                out[i*values.shape[1]:(i+1)*values.shape[1],i*7:(i+1)*7]=b
            return out
        def aim(flat):
            z=evaluate(flat)
            return ((z['p']+distance[:,None]*z['r'][:,:,2]-hits)*1000.)[:free].ravel()
        def aim_jac(flat):
            z=evaluate(flat)
            return block((z['jp']+distance[:,None,None]*z['ja'])*1000.)[:free*3]
        def cone(flat):
            z=evaluate(flat)
            return (np.sum(axis0*z['r'][:,:,2],axis=1)-cos_limit)[:free]
        def cone_jac(flat):
            z=evaluate(flat)
            return block(np.einsum('ni,nij->nj',axis0,z['ja'])[:,None,:])[:free]
        def roll_constraint(flat):
            z=evaluate(flat)
            return np.array([np.cos(np.radians(axial_roll_deg(o,r)))-cos_roll
                             for o,r in zip(original[:free],z['r'][:free])])
        def roll_jac(flat):
            z=evaluate(flat); rows=np.zeros((n,1,7))
            b=roll_constraint(flat)
            def check():
                stop()
                if time.monotonic()>trial_deadline:
                    raise TimeoutError("integrated surface roll budget")
            # Same one-sided finite differences, bounds and evaluation order.
            # Only independent FK hypotheses are batched.
            perturbed=[]; steps=[]
            for i,q in enumerate(z['q'][:free]):
                for j in range(7):
                    check()
                    zz=q.copy(); h=1e-6 if q[j]+1e-6<=model.upper[j] else -1e-6
                    zz[j]+=h
                    perturbed.append(zz); steps.append(h)
            _,rotations,_,_=optimizer_fk_batch(model,perturbed,backend,check)
            for k,(r,h) in enumerate(zip(rotations,steps)):
                check()
                i,j=divmod(k,7)
                value=np.cos(np.radians(axial_roll_deg(original[i],r)))-cos_roll
                rows[i,0,j]=(value-b[i])/h
            return block(rows)[:free]
        def objective(flat):
            z=evaluate(flat); q=z['q']; p=z['p']
            vv=D@q/v; aa=A@q/a
            # All rows remain constrained to their original surface hits.
            # A curvature preference at sharp corners changes nozzle pose,
            # not surface coverage; actual retimed geometry still gets checked.
            curvature=(C@p)*weights[1:-1,None]/.002
            reg=(q-seed)*.02
            return float(np.sum(vv**2)+4*np.sum(aa**2)+corner_gain*np.sum(curvature**2)+np.sum(reg**2))
        def gradient(flat):
            z=evaluate(flat); q=z['q']; p=z['p']
            g=2*D.T@(D@q/v**2)+8*A.T@(A@q/a**2)+.0008*(q-seed)
            gp=2*corner_gain*C.T@((C@p)*weights[1:-1,None]**2/.002**2)
            return (g+np.einsum('ni,nij->nj',gp,z['jp'])).ravel()
        restrictions=[dict(type="eq",fun=aim,jac=aim_jac),dict(type="ineq",fun=cone,jac=cone_jac)]
        if roll_limit<180.:
            restrictions.append(dict(type="ineq",fun=roll_constraint,jac=roll_jac))
        try:
            fit=minimize(objective,x,jac=gradient,bounds=list(zip(lo,hi)),constraints=restrictions,
                         method="SLSQP",options=dict(maxiter=60,ftol=1e-8))
            trial_x=fit.x
        except TimeoutError:
            trial_x=cache.get("x",x)
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
            log(f"Integrated surface {trial+1}: numerical solver rejected: {exc}")
            continue
        if not np.isfinite(trial_x).all():
            continue
        x=np.clip(trial_x,lo,hi)
        q=x.reshape(n,7).copy()
        corrected=[]
        for i,(t,joints) in enumerate(zip(targets,q)):
            stop()
            valid=valid_replacement(model,joints,distance[i],hits[i],original[i],constraints[t.row_index],tilt_deg)
            if valid is None:
                break
            p,r,_,_=valid
            if abs(axial_roll_deg(original[i],r))>roll_limit+1e-6:
                break
            corrected.append([*p,*Rotation.from_matrix(r).as_quat()])
        if len(corrected)!=n:
            log(f"Integrated surface {trial+1}: source-hit/tilt/roll constraints not met")
            continue
        if any(np.max(np.abs(q-old))<1e-5 for old in seen):
            continue
        seen.append(q.copy())
        log(f"Integrated surface {trial+1}: exact source constraints checked; "
            f"{np.count_nonzero(weights)} corner-weighted rows; pending live certification")
        yield q,np.asarray(corrected),distance.copy()
