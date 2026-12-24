"""Bounded common-axis hypotheses for explicit ATX side surface strokes.

Original surface hits and per-knot standoff are retained. The caller must
certify all edges, exact fixed-speed timing, live approach and collision state.
This module never changes limits, other route methods or the conveyor clock.
"""
import time
import numpy as np
from scipy.spatial.transform import Rotation
from Waypoint_Alternatives import pose_geometry, axial_roll_deg, AIM_TOL_M


def side_recovery_window(node, targets, *, maximum_rows=120):
    """Only fully tagged exterior side strokes at a fixed ATX cruise qualify."""
    rows = [t.row_index for t in targets]
    windows = getattr(node, "fixed_x_side_windows", {})
    constraints = getattr(node, "alternative_constraints", {})
    if (not 4 <= len(rows) <= maximum_rows or any(i not in windows or i not in constraints
            or i in getattr(node, "fixed_x_hole_rows", set())
            or i in getattr(node, "fixed_x_internal_rows", set()) for i in rows)):
        return None
    lo = getattr(node.args, "fixed_x_min_paint_speed_mm_s", None)
    hi = getattr(node.args, "fixed_x_paint_speed_mm_s", None)
    if lo is None or hi is None or not np.isfinite([lo, hi]).all() or lo <= 0 or abs(lo-hi)>1e-8:
        return None
    values = np.asarray([windows[i] for i in rows], float)
    if not np.isfinite(values).all() or np.any(values<=0) or np.ptp(values)>1e-8:
        return None
    return float(values[0])


def common_axis_candidates(model, targets, reference, seed, constraints, tilt_deg,
                           roll_limit, jump_limit, stop=lambda:None, *, budget=12.):
    """Trace IK along the same ordered surface-hit points using common axes.

    Start with the middle source orientation, then try the endpoints and
    quarter points. Each direction must meet every original tilt constraint.
    No candidate is an execution plan, even if every IK knot is reachable.
    """
    reference, seed = np.asarray(reference,float), np.asarray(seed,float)
    n = len(targets)
    if (not 4<=n<=120 or reference.shape!=(n,7) or seed.shape!=(n,7)
            or not np.isfinite(reference).all() or not np.isfinite(seed).all()
            or not 0<=tilt_deg<=45. or not 0<=roll_limit<=180.
            or not np.isfinite(jump_limit) or jump_limit<=0
            or any(t.row_index not in constraints for t in targets)):
        return
    source = [pose_geometry(t,constraints[t.row_index]) for t in targets]
    hits = np.asarray([x[0] for x in source])
    originals = np.asarray([x[1] for x in source])
    selected_axes = Rotation.from_quat(reference[:,3:]).as_matrix()[:,:,2]
    distance = np.einsum("ij,ij->i",hits-reference[:,:3],selected_axes)
    for i,t in enumerate(targets):
        c=constraints[t.row_index]
        if (not c.minimum_m-AIM_TOL_M<=distance[i]<=c.maximum_m+AIM_TOL_M
                or np.linalg.norm(reference[i,:3]+distance[i]*selected_axes[i]-hits[i])>AIM_TOL_M):
            return
        distance[i]=np.clip(distance[i],c.minimum_m,c.maximum_m)
    deadline=time.monotonic()+budget
    seen=[]
    for k in dict.fromkeys((n//2,0,n-1,n//4,3*n//4)):
        rotation=originals[k]
        if any(np.degrees(np.arccos(np.clip(r[:,2]@rotation[:,2],-1.,1.)))>tilt_deg+1e-6
               for r in originals):
            continue
        xyz=hits-distance[:,None]*rotation[:,2]
        if np.any(np.linalg.norm(np.diff(xyz,axis=0),axis=1)<1e-8):
            continue
        for reverse, initial in ((False,seed[0]),(True,seed[-1]),(False,(model.lower+model.upper)/2)):
            indices=list(range(n))
            if reverse: indices.reverse()
            q=[]
            corrected=[]
            for i in indices:
                stop()
                if time.monotonic()>=deadline:return
                try:
                    item=model.solve(xyz[i],rotation,q[-1] if q else initial)
                    if item is None:break
                    joints=np.asarray(item[0],float)
                    if (joints.shape!=(7,) or not np.isfinite(joints).all()
                            or np.any(joints<model.lower) or np.any(joints>model.upper)
                            or (q and np.max(np.abs(joints-q[-1]))>jump_limit+1e-9)):
                        break
                    p,r,*_=model.fk(joints)
                    if (np.linalg.norm(p-xyz[i])>1e-5
                            or np.linalg.norm(r[:,2]-rotation[:,2])>1e-4
                            or np.linalg.norm(p+distance[i]*r[:,2]-hits[i])>AIM_TOL_M
                            or abs(axial_roll_deg(originals[i],r))>roll_limit+1e-6):
                        break
                    q.append(joints)
                    corrected.append([*p,*Rotation.from_matrix(r).as_quat()])
                except (ValueError, np.linalg.LinAlgError):
                    break
            if len(q)!=n:continue
            q=np.asarray(q[::-1] if reverse else q)
            corrected=np.asarray(corrected[::-1] if reverse else corrected)
            if any(np.max(np.abs(q-old))<1e-5 for old in seen):continue
            seen.append(q.copy())
            yield q,corrected,distance.copy()


def exact_side_candidates(model,targets,seed,initial,velocity,acceleration,speed,
                          roll_limit,jump_limit,stop=lambda:None,*,budget=None,source_times=None):
    """Long-stroke exact TCP/axis continuation, with predictive redundant IK.

    The pose sequence and uniform arc clock are immutable. Prefer the
    predicted joint velocity instead of repeatedly selecting an unrelated
    IK branch. Every numerical path still needs the live controller preflight.
    """
    n=len(targets)
    if not 4<=n<=2048 or not np.isfinite(speed) or speed<=0:return
    ref=np.asarray([[t.x,t.y,t.z,t.qx,t.qy,t.qz,t.qw] for t in targets],float)
    if not np.isfinite(ref).all():return
    rotations=Rotation.from_quat(ref[:,3:]).as_matrix()
    if source_times is None:
        dt=np.linalg.norm(np.diff(ref[:,:3],axis=0),axis=1)/speed
    else:
        times=np.asarray(source_times,float)
        if times.shape!=(n,) or not np.isfinite(times).all():return
        dt=np.diff(times)
    if np.any(dt<1e-7):return
    seed=np.asarray(seed,float) if seed is not None else None
    if seed is not None and (seed.shape!=(n,7) or not np.isfinite(seed).all()):seed=None
    initial=np.asarray(initial,float)
    velocity,acceleration=np.asarray(velocity,float),np.asarray(acceleration,float)
    if (initial.shape!=(7,) or any(a.shape!=(7,) or not np.isfinite(a).all() or np.any(a<=0)
            for a in (velocity,acceleration))):return
    span=np.maximum(model.upper-model.lower,1e-9)
    deadline=time.monotonic()+(max(25.,min(80.,n*.22)) if budget is None else budget)
    def solve(i,guess):
        stop()
        if time.monotonic()>=deadline:return None
        try:
            sol=model.solve(ref[i,:3],rotations[i],np.clip(guess,model.lower,model.upper))
            if sol is None:return None
            q=np.asarray(sol[0],float)
            if q.shape!=(7,) or not np.isfinite(q).all() or np.any(q<model.lower) or np.any(q>model.upper):return None
            p,r,*_=model.fk(q)
            ep=np.linalg.norm(p-ref[i,:3]);ea=np.linalg.norm(r[:,2]-rotations[i,:,2])
            roll=axial_roll_deg(rotations[i],r)
            if ep>1e-5 or ea>1e-4 or abs(roll)>roll_limit+1e-6:return None
            return q,roll,ep,ea
        except (ValueError,np.linalg.LinAlgError):return None
    seen=[]
    # Interleave forward/reverse starts rather than exhausting one direction.
    starts=[]
    for reverse in (False,True):
        i=n-1 if reverse else 0
        guesses=[seed[i]] if seed is not None else []
        guesses.extend((initial,(model.lower+model.upper)*.5))
        if hasattr(model,"seeds"):guesses.extend(list(model.seeds(initial,6))[2:])
        starts.append(guesses)
    for k in range(max(map(len,starts))):
        for reverse in (False,True):
            if time.monotonic()>=deadline:return
            choices=starts[int(reverse)]
            if k>=len(choices):continue
            order=list(range(n-1,-1,-1) if reverse else range(n))
            first=solve(order[0],choices[k])
            if first is None:continue
            path=[first];last_v=None;last_dt=None
            for prev,i in zip(order,order[1:]):
                h=dt[min(prev,i)];q=path[-1][0]
                predicted=q if last_v is None else q+np.clip(last_v*h,-jump_limit,jump_limit)
                guesses=[predicted]
                if last_v is not None:guesses.append(q)
                if seed is not None:guesses.append(seed[i])
                options=[]
                for j,g in enumerate(guesses):
                    sol=solve(i,g)
                    if sol is None:continue
                    delta=sol[0]-q
                    if np.max(np.abs(delta))>jump_limit+1e-9:continue
                    v=delta/h
                    vr=float(np.max(np.abs(v)/velocity))
                    ar=0. if last_v is None else float(np.max(np.abs(v-last_v)/(.5*(h+last_dt)*acceleration)))
                    margin=np.minimum(sol[0]-model.lower,model.upper-sol[0])/span
                    score=max(vr,ar)+.01*(vr+ar)+.0001*float(np.sum(1/(.01+margin)))
                    options.append((score,sol,v))
                    # An already gentle predictor does not need another IK.
                    if j==0 and max(vr,ar)<.35:break
                if not options:break
                _,sol,last_v=min(options,key=lambda x:x[0])
                path.append(sol);last_dt=h
            if len(path)!=n:continue
            if reverse:path.reverse()
            q=np.asarray([p[0] for p in path])
            if any(np.max(np.abs(q-old))<1e-5 for old in seen):continue
            seen.append(q)
            yield path
            if len(seen)>=4:return
