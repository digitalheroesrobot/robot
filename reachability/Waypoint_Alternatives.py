"""Bounded spray-axis replacement candidates for trajectory analysis only.

A replacement retains the intended spray hit point. It is NOT a collision
proof or controller command. Distances are metres, angles radians internally.
"""
from dataclasses import dataclass, replace
import math
import time
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from World_X_Search import hand_reach_bound
from Standoff_Search import MIN_WORKING_DISTANCE_MM, RECORDED_GAP_TOLERANCE_M

MAX_TILT_DEG = 10.0
MAX_FIXED_X_TILT_DEG = 45.0  # explicit per-run opt-in; other planners stay at 10 degrees
# A numerical aim tolerance, separate from mesh/paint process validation.
AIM_TOL_M = 0.0001
SURFACE_FIELDS = ("surface_tool_x_m", "surface_tool_y_m", "surface_tool_z_m")


@dataclass(frozen=True)
class SurfaceConstraint:
    """Recorded tool-local surface offset; invariant under frame translation."""
    tool_offset_m: tuple
    minimum_m: float
    maximum_m: float
    source: str


def constraints_from_rows(rows, bounds, explicit_nominal_mm=None):
    """Only opt in with recorded surface data or an explicit nominal distance.

    An inferred hit point from a pose-only CSV is labeled as such, and is
    not evidence of contact with the actual product mesh.
    """
    result = {}
    for i, row in enumerate(rows, 1):
        if row.get("route_method") == "HOLE":
            continue
        present = [row.get(k, "") not in ("", None) for k in SURFACE_FIELDS]
        if any(present):
            if not all(present):
                raise ValueError(f"Incomplete recorded surface offset at row {i}")
            v = np.array([float(row[k]) for k in SURFACE_FIELDS])
            source = str(row.get("surface_point_source") or "RECORDED_OR_LEGACY_INFERRED")
            if source not in ("PICKED_SURFACE","INFERRED_FROM_IMPORTED_POSE",
                              "RECORDED_OR_LEGACY_INFERRED","CIRCULAR_VOID_PLANE","INTERNAL_BORE_SURFACE"):
                raise ValueError(f"Unknown surface point provenance at row {i}")
        elif explicit_nominal_mm is not None and not row.get("working_distance_mm"):
            v = np.array([0., 0., float(explicit_nominal_mm) / 1000.])
            source = "INFERRED_FROM_EXPLICIT_NOMINAL"
        else:
            continue
        if not np.all(np.isfinite(v)):
            raise ValueError(f"Invalid surface offset at row {i}")
        distance = float(np.linalg.norm(v))
        # An off-axis picked point cannot be assumed to be the original spray
        # hit point. Refuse replacement instead of silently changing coverage.
        if v[2] <= 0 or np.linalg.norm(v[:2]) > AIM_TOL_M:
            continue
        floor = MIN_WORKING_DISTANCE_MM/1000.
        if distance < floor - RECORDED_GAP_TOLERANCE_M:
            raise ValueError(f"Recorded surface distance below 50 mm at row {i}: "
                             f"{distance*1000:.9f} mm")
        # Input already passed the recorded-gap policy in distance_bounds.
        # Round only the permitted interval up to the physical floor. Keep
        # the actual tool offset so the intended surface hit never moves.
        distance = max(floor, distance)
        cap = float(bounds.get(i, 0.))
        if not math.isfinite(cap) or cap < 0.:
            raise ValueError(f"Invalid advancement cap at row {i}")
        # No retreat beyond the original recorded distance, and no reduction
        # below either the existing standoff policy or the absolute floor.
        minimum = max(MIN_WORKING_DISTANCE_MM/1000., distance-cap)
        if source=="INTERNAL_BORE_SURFACE":
            # Geometry already has a sampled gun insertion/withdrawal witness.
            # Do not allow an alternative TCP or extra tilt to invalidate it;
            # retain the exact pose/roll planning path rather than hole mode.
            continue
        result[i] = SurfaceConstraint(tuple(v), minimum, distance, source)
    return result


def confirmed_nominal_constraints(targets, nominal_mm):
    """Explicit diagnostic assumption for pose-only CSVs (no mesh evidence)."""
    distance = float(nominal_mm) / 1000.
    if not math.isfinite(distance) or distance < MIN_WORKING_DISTANCE_MM/1000.:
        raise ValueError("Nominal distance must be at least 50 mm")
    return {t.row_index: SurfaceConstraint((0.,0.,distance), distance, distance,
             "INFERRED_FROM_EXPLICIT_NOMINAL") for t in targets}


def pose_geometry(target, constraint):
    rotation = Rotation.from_quat([target.qx,target.qy,target.qz,target.qw]).as_matrix()
    p = np.array([target.x,target.y,target.z])
    return p + rotation @ np.asarray(constraint.tool_offset_m), rotation


def _valid_joint_distance(model, joint_values, distance, constraint):
    return (np.all(np.isfinite(joint_values)) and math.isfinite(distance)
            and constraint.minimum_m-1e-10 <= distance <= constraint.maximum_m+1e-10
            and np.all(joint_values >= model.lower-1e-10)
            and np.all(joint_values <= model.upper+1e-10))


def _valid_surface_pose(p, r, distance, surface, rotation, tilt_deg):
    axis = r[:,2]
    aim_error = float(np.linalg.norm(p + distance*axis - surface))
    tilt = math.degrees(math.acos(float(np.clip(rotation[:,2]@axis,-1.,1.))))
    if aim_error > AIM_TOL_M or tilt > tilt_deg+1e-6:
        return None
    return p, r, aim_error, tilt


def valid_replacement(model, joint_values, distance, surface, rotation, constraint,
                      tilt_deg=MAX_TILT_DEG):
    """Check the actual forward kinematics, never a solver success flag alone."""
    if not _valid_joint_distance(model,joint_values,distance,constraint):
        return None
    p, r, _, _ = model.fk(joint_values)
    return _valid_surface_pose(p,r,distance,surface,rotation,tilt_deg)


def solve_replacement(model, target, constraint, seed, *, previous=None,
                      delta_limit=None, tilt_deg=MAX_TILT_DEG, stop=lambda:None,
                      deadline=math.inf):
    """Constrained redundant IK, with surface-hit equality and tilt cone.

    A fixed 50 mm input has exactly fixed distance. When the UI supplies an
    independently measured advancement cap, that restricted interval is used.
    The cost prefers the original axis/distance and a smooth joint state.
    """
    if not (math.isfinite(tilt_deg) and 0. <= tilt_deg <= MAX_FIXED_X_TILT_DEG):
        raise ValueError("Alternative tilt exceeds supported 45-degree maximum")
    surface, original = pose_geometry(target, constraint)
    axis0 = original[:,2]
    cos_limit = math.cos(math.radians(tilt_deg))
    lo, hi = model.lower.copy(), model.upper.copy()
    if previous is not None:
        previous = np.asarray(previous,dtype=float)
        if delta_limit is None:
            raise ValueError("Missing timed joint delta limit")
        lo = np.maximum(lo,previous-delta_limit)
        hi = np.minimum(hi,previous+delta_limit)
    if np.any(lo > hi):
        return None
    fixed = constraint.maximum_m-constraint.minimum_m <= 1e-10
    span = np.maximum(model.span, 1e-9)
    seed = np.clip(np.asarray(seed,dtype=float),lo,hi)
    reference = seed if previous is None else previous
    d0 = constraint.maximum_m
    x0 = seed if fixed else np.r_[seed,d0]
    bounds = list(zip(lo,hi))
    if not fixed:
        bounds.append((constraint.minimum_m,constraint.maximum_m))
    def check():
        stop()
        if time.monotonic() >= deadline:
            raise TimeoutError("alternative candidate budget")
    cache = {}
    def evaluate(x):
        check()
        key = x.tobytes()
        if cache.get("key") != key:
            q = x if fixed else x[:-1]
            d = d0 if fixed else float(x[-1])
            p,r,jp,ja = model.fk(q)
            cache.update(key=key,q=q,d=d,p=p,r=r,jp=jp,ja=ja)
        return cache
    def aim(x):
        v=evaluate(x)
        return v["p"]+v["d"]*v["r"][:,2]-surface
    def aim_jac(x):
        v=evaluate(x); j=v["jp"]+v["d"]*v["ja"]
        return j if fixed else np.column_stack((j,v["r"][:,2]))
    def cone(x):
        v=evaluate(x)
        return float(axis0@v["r"][:,2]-cos_limit)
    def cone_jac(x):
        v=evaluate(x);j=axis0@v["ja"]
        return j if fixed else np.r_[j,0.]
    def objective(x):
        v=evaluate(x)
        e=(v["q"]-reference)/span
        # Tilt penalty dominates joint posture preference; nearby valid
        # rest poses reduce needless replacement of already-good waypoints.
        axis_error=1.-float(axis0@v["r"][:,2])
        distance_error=(v["d"]-d0)/.05
        return axis_error + .002*float(e@e)+.01*distance_error**2
    def objective_jac(x):
        v=evaluate(x)
        j=-(axis0@v["ja"])+.004*(v["q"]-reference)/(span*span)
        return j if fixed else np.r_[j,.02*(v["d"]-d0)/.05**2]
    result=minimize(objective,x0,jac=objective_jac,method="SLSQP",bounds=bounds,
                    constraints=[dict(type="eq",fun=aim,jac=aim_jac),
                                 dict(type="ineq",fun=cone,jac=cone_jac)],
                    options=dict(maxiter=90,ftol=1e-10))
    check()
    q = np.asarray(result.x if fixed else result.x[:-1])
    d = d0 if fixed else float(result.x[-1])
    if np.any(q<lo-1e-9) or np.any(q>hi+1e-9):
        return None
    checked=valid_replacement(model,q,d,surface,original,constraint,tilt_deg)
    if checked is None:
        return None
    p,r,error,tilt=checked
    quat=Rotation.from_matrix(r).as_quat()
    pose=replace(target,x=float(p[0]),y=float(p[1]),z=float(p[2]),
                 qx=float(quat[0]),qy=float(quat[1]),qz=float(quat[2]),qw=float(quat[3]))
    return pose,q,d,error,tilt


def replacement_geometry_interval(model, targets, relative_s, direction, constraints,
                                  speed_m_s, tilt_deg=MAX_TILT_DEG):
    """Necessary expanded reach envelope, not a sufficient reachability test."""
    center,radius,axial=hand_reach_bound(model)
    direction=np.asarray(direction,dtype=float)
    low,high=-math.inf,math.inf
    for t,ts in zip(targets,relative_s):
        c=constraints.get(t.row_index)
        if c is None:
            return None
        s,r=pose_geometry(t,c)
        axis=r[:,2]
        # |(d+axial)*axis_new-(d0+axial)*axis_old| upper bound.
        # Include measured distance range and maximum permitted angular change.
        expansion=(c.maximum_m-c.minimum_m +
                   2.*max(abs(c.minimum_m+axial),abs(c.maximum_m+axial))*
                   math.sin(math.radians(tilt_deg)/2.))
        v=s-(c.maximum_m+axial)*axis-center+speed_m_s*ts*direction
        projection=float(v@direction)
        disc=(radius+expansion)**2-float(np.dot(v-projection*direction,v-projection*direction))
        if disc < -1e-10:
            return None
        root=math.sqrt(max(0.,disc))
        low=max(low,-projection-root)
        high=min(high,-projection+root)
    return (low,high) if low<=high+1e-10 else None


def axial_roll_deg(original, selected):
    """Roll after minimal-axis swing; the tilt is separately bounded."""
    a,b=original[:,2],selected[:,2]
    cross=np.cross(a,b)
    norm=float(np.linalg.norm(cross))
    if norm > 1e-12:
        angle=math.atan2(norm,float(a@b))
        transported=Rotation.from_rotvec(cross*(angle/norm)).as_matrix()@original
    else:
        transported=original
    relative=transported.T@selected
    return math.degrees(math.atan2(relative[1,0],relative[0,0]))


def _audit(target, constraint, result):
    pose,q,d,error,tilt=result
    surface,nominal=pose_geometry(target,constraint)
    actual=Rotation.from_quat([pose.qx,pose.qy,pose.qz,pose.qw]).as_matrix()
    shift=float(np.linalg.norm(np.array([pose.x-target.x,pose.y-target.y,pose.z-target.z])))
    return dict(replaced=bool(shift>1e-5 or tilt>1e-3),
                tilt_deg=float(tilt),standoff_mm=float(d*1000.),
                aim_error_mm=float(error*1000.),tcp_deviation_mm=shift*1000.,
                surface_source=constraint.source,surface_robot_m=surface.tolist(),
                roll_deg=float(axial_roll_deg(nominal,actual)))


def validate_alternative_path(model, targets, constraints, selected, stop=lambda:None,
                              tilt_deg=MAX_TILT_DEG):
    """Sample edges against both selected TCP and the original intended hit path.

    This does not establish valve mesh clearance or correct physical coating.
    If long source edges cannot meet the numerical tolerances, refuse the
    hypothesis rather than fabricating a complete route.
    """
    poses=[z[0] for z in selected]
    values=[(z[1],0.,z[3],0.) for z in selected]
    source=[pose_geometry(t,constraints[t.row_index]) for t in targets]
    from scipy.spatial.transform import Slerp
    # Every sample uses exactly the original interpolation and tolerances.
    # Reuse each edge's rotation interpolator and the FK pose already
    # evaluated by AxialIK rather than computing it again for the spray hit.
    edge_interpolators={}
    def validate_sample(index,alpha,q,p,r):
        stop()
        a=max(0,index-1);b=index
        ca,cb=constraints[targets[a].row_index],constraints[targets[b].row_index]
        point=source[a][0]*(1.-alpha)+source[b][0]*alpha
        if a==b:
            original=source[a][1]
        else:
            if index not in edge_interpolators:
                edge_interpolators[index]=Slerp([0.,1.],Rotation.from_matrix([source[a][1],source[b][1]]))
            original=edge_interpolators[index]([alpha]).as_matrix()[0]
        distance=selected[a][2]*(1.-alpha)+selected[b][2]*alpha
        interpolated=SurfaceConstraint((0.,0.,distance),
            ca.minimum_m*(1.-alpha)+cb.minimum_m*alpha,
            ca.maximum_m*(1.-alpha)+cb.maximum_m*alpha,"INTERPOLATED")
        return (_valid_joint_distance(model,np.asarray(q),distance,interpolated)
                and _valid_surface_pose(p,r,distance,point,original,tilt_deg) is not None)

    # Existing generic/test model interface remains supported. Only the real
    # AxialIK implementation can share its actual FK evaluations.
    shared=getattr(model,"checked_samples_with_pose",None)
    if callable(shared):
        return shared(poses,values,stop=stop,sample_validator=validate_sample) is not None
    sampled=model.checked_samples(poses,values,stop=stop)
    if sampled is None:
        return False
    for index,alpha,q in sampled:
        stop()
        p,r,_,_=model.fk(q)
        if not validate_sample(index,alpha,q,p,r):
            return False
    return True


def alternative_candidate(model, targets, relative_s, seed, velocity, constraints,
                          roll_limit, jump_limit, stop, deadline, seed_count=12, gpu_first=False, tilt_deg=MAX_TILT_DEG):
    """Trace continuous replacement poses; optional CUDA endpoint proposals."""
    if any(t.row_index not in constraints for t in targets):
        return None
    velocity=np.asarray(velocity,dtype=float)
    def check():
        stop()
        if time.monotonic()>=deadline:
            raise TimeoutError("alternative candidate budget")
    def solve(index,previous,delta=None,initial_seed=None):
        check()
        t=targets[index];c=constraints[t.row_index]
        seed_value=initial_seed if previous is None else previous
        previous_limit=delta
        # First try exactly the recorded pose. Only change attack angle/distance
        # if that solution fails or cannot connect within the timed limits.
        surface,r=pose_geometry(t,c)
        original=np.array([t.x,t.y,t.z])
        exact=model.solve(original,r,seed_value)
        if exact is not None:
            q,roll,_,_=exact
            admissible=(abs(roll)<=roll_limit+1e-6 and
                        (previous is None or np.all(np.abs(q-previous)<=previous_limit+1e-9)))
            if admissible:
                checked=valid_replacement(model,q,c.maximum_m,surface,r,c,tilt_deg=tilt_deg)
                if checked is not None:
                    p,rotation,error,tilt=checked
                    quat=Rotation.from_matrix(rotation).as_quat()
                    pose=replace(t,x=float(p[0]),y=float(p[1]),z=float(p[2]),
                                 qx=float(quat[0]),qy=float(quat[1]),qz=float(quat[2]),qw=float(quat[3]))
                    return pose,q,c.maximum_m,error,tilt
        result=solve_replacement(model,t,c,seed_value,previous=previous,delta_limit=delta,
                                 stop=check,deadline=deadline,tilt_deg=tilt_deg)
        if result is not None and abs(_audit(t,c,result)["roll_deg"])<=roll_limit+1e-6:
            return result
        return None

    # Independent endpoint feasibility limits unnecessary whole-stroke attempts.
    # Try a diverse seed set at each endpoint before tracing either direction.
    endpoints={}
    for index in dict.fromkeys((0,len(targets)-1)):
        initial=[]
        seeds=list(model.seeds(seed,seed_count))
        if gpu_first:
            from Compute_Backend import get_backend,axial_gpu_seeds
            backend=get_backend()
            if backend.cp is not None:
                t=targets[index]
                position=np.array([t.x,t.y,t.z])
                rotation=Rotation.from_quat([t.qx,t.qy,t.qz,t.qw]).as_matrix()
                seeds=list(axial_gpu_seeds(model,position,rotation,seeds,backend,check))+seeds
        for q in seeds:
            check()
            sol=solve(index,None,initial_seed=q)
            if sol is not None and not any(np.max(np.abs(sol[1]-x[1]))<.1 for x in initial):
                initial.append(sol)
                if len(initial)>=4:
                    break
        if not initial:
            return None
        endpoints[index]=initial

    for reverse in (False,True):
        indices=list(range(len(targets)))
        if reverse:
            indices.reverse()
        for first in endpoints[indices[0]]:
            selected=[first]
            for a,b in zip(indices,indices[1:]):
                dt=abs(float(relative_s[b]-relative_s[a]))
                delta=np.minimum(velocity*dt,jump_limit)
                item=solve(b,selected[-1][1],delta)
                if item is None:
                    break
                selected.append(item)
            if len(selected)!=len(targets):
                continue
            if reverse:
                selected.reverse()
            if validate_alternative_path(model,targets,constraints,selected,stop=check,tilt_deg=tilt_deg):
                return selected,[_audit(t,constraints[t.row_index],v) for t,v in zip(targets,selected)]
    return None

