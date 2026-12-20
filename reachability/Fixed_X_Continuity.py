"""Bounded, whole-stroke redundant IK search; candidates are not certificates."""
import time
import numpy as np
from scipy.spatial.transform import Rotation


def continuous_paths(model, poses, seeds, velocity, acceleration, speed,
                     roll_limit, jump_limit, stop=lambda: None, *, budget=8.,
                     beam_width=3):
    """Search in both directions, retaining velocity history in the beam.

    TCP positions and spray axes are fixed. Rank by worst normalized velocity
    and acceleration, then joint-limit margin and total motion. The timing
    estimates are ranking heuristics only; the exact controller spline must
    still be certified by the caller.
    """
    poses, seeds = np.asarray(poses,float), np.asarray(seeds,float)
    velocity, acceleration = np.asarray(velocity,float), np.asarray(acceleration,float)
    if (poses.ndim!=2 or poses.shape[1]!=7 or len(poses)<2
            or not np.isfinite(poses).all() or seeds.shape!=(len(poses),7)
            or not np.isfinite(seeds).all() or not np.isfinite(speed) or speed<=0
            or any(x.shape!=(7,) or not np.isfinite(x).all() or np.any(x<=0)
                   for x in (velocity,acceleration))):
        return
    rotations=Rotation.from_quat(poses[:,3:]).as_matrix()
    dt=np.maximum(np.linalg.norm(np.diff(poses[:,:3],axis=0),axis=1)/speed,1e-4)
    span=np.maximum(model.upper-model.lower,1e-9)
    deadline=time.monotonic()+budget
    yielded=set()
    for reverse in (False,True):
        end=deadline if reverse else time.monotonic()+max(0.,deadline-time.monotonic())*.5
        indices=list(range(len(poses)))
        if reverse:
            indices.reverse()
        beam=[(0.,0.,[],None)]
        for k,i in enumerate(indices):
            stop()
            if time.monotonic()>=end:
                beam=[]
                break
            expanded=[]
            step=dt[min(i,indices[k-1])] if k else None
            previous_step=dt[min(indices[k-1],indices[k-2])] if k>1 else None
            for peak,cost,path,last_v in beam:
                previous=path[-1][0] if path else None
                initial=[seeds[i]]
                if previous is not None:
                    initial=[previous]+([previous+last_v*step] if last_v is not None else [])+initial
                else:
                    initial += list(model.seeds(seeds[i],3))
                for s in initial:
                    stop()
                    if time.monotonic()>=end:
                        break
                    try:
                        item=model.solve(poses[i,:3],rotations[i],np.clip(s,model.lower,model.upper))
                    except (ValueError,np.linalg.LinAlgError):
                        continue
                    if item is None:
                        continue
                    q,roll,*_=item
                    if (not np.isfinite(q).all() or not np.isfinite(roll)
                            or np.any(q<model.lower) or np.any(q>model.upper)
                            or abs(roll)>roll_limit+1e-6):
                        continue
                    if previous is not None and np.max(np.abs(q-previous))>jump_limit+1e-9:
                        continue
                    v=(q-previous)/step if previous is not None else None
                    vr=float(np.max(np.abs(v)/velocity)) if v is not None else 0.
                    ar=float(np.max(np.abs(v-last_v)/acceleration)/(.5*(step+previous_step))) if last_v is not None else 0.
                    margin=np.minimum(q-model.lower,model.upper-q)/span
                    penalty=.001*float(np.sum(1/(.02+margin)))
                    # Same current joint state with a different incoming velocity
                    # is not necessarily the same dynamic hypothesis.
                    if any(np.max(np.abs(q-p[-1][0]))<1e-4 and
                           (v is None or np.max(np.abs(v-pv))<.01)
                           for _,_,p,pv in expanded):
                        continue
                    expanded.append((max(peak,vr,ar),cost+vr*vr+ar*ar+penalty,path+[item],v))
            beam=sorted(expanded,key=lambda b:b[:2])[:beam_width]
            if not beam:
                break
        for _,_,path,_ in beam:
            if len(path)!=len(poses):
                continue
            if reverse:
                path=path[::-1]
            key=tuple(np.round(np.asarray([p[0] for p in path]).ravel(),5))
            if key not in yielded:
                yielded.add(key)
                yield path
