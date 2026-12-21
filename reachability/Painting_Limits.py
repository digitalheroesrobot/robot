"""Shared strict live joint-limit interpretation for analysis and execution."""
import math
import numpy as np
from Painting_Timing import PlanRejected

JOINTS=[f"openarmx_left_joint{i}" for i in range(1,8)]

LIMIT_KEYS=("has_velocity_limits","max_velocity","has_acceleration_limits","max_acceleration",
            "has_position_limits","min_position","max_position","has_jerk_limits","max_jerk")


POSITION_LIMIT_KEYS=("has_position_limits","min_position","max_position")


def resolve_position_limits(model, values, PT):
    """Position-only subset of the live analysis/execution limit policy.

    All seven URDF bounds remain authoritative; explicit MoveIt overrides can
    only tighten them. Unset optional parameters inherit the URDF bounds.
    No velocity, acceleration or jerk parameters are required in this stage.
    """
    if len(values)!=len(JOINTS)*len(POSITION_LIMIT_KEYS):
        raise PlanRejected("Incomplete live joint position limits")
    lower=np.asarray(model.lower,dtype=float).copy()
    upper=np.asarray(model.upper,dtype=float).copy()
    if (lower.shape!=(len(JOINTS),) or upper.shape!=lower.shape
            or not np.isfinite(lower).all() or not np.isfinite(upper).all()
            or np.any(lower>=upper)):
        raise PlanRejected("Invalid live URDF joint position bounds")
    inherited=[]
    for i,j in enumerate(JOINTS):
        flag,lo,hi=values[3*i:3*i+3]
        if flag.type not in (PT.PARAMETER_NOT_SET,PT.PARAMETER_BOOL):
            raise PlanRejected(f"{j}.has_position_limits: invalid Boolean limit flag")
        def number(v,key):
            if v.type==PT.PARAMETER_NOT_SET: return None
            if v.type==PT.PARAMETER_DOUBLE: n=float(v.double_value)
            elif v.type==PT.PARAMETER_INTEGER: n=float(v.integer_value)
            else: raise PlanRejected(f"{j}.{key}: invalid numeric joint limit")
            if not math.isfinite(n): raise PlanRejected(f"{j}.{key}: invalid numeric joint limit {n}")
            return n
        l,h=number(lo,"min_position"),number(hi,"max_position")
        if l is None or h is None: inherited.append(j)
        if l is not None: lower[i]=max(lower[i],l)
        if h is not None: upper[i]=min(upper[i],h)
        if lower[i]>=upper[i]:
            raise PlanRejected(f"{j}: incompatible URDF and MoveIt position bounds")
    model.lower=lower; model.upper=upper
    model.center=(lower+upper)/2.; model.span=upper-lower
    return inherited


def resolve_joint_limits(model, values, PT, velocity_scale, acceleration_scale):
    """Use live URDF bounds plus explicit MoveIt position overrides.

    Humble leaves optional min/max_position parameters unset when the URDF
    already defines position limits. Dynamics must still be positive and
    explicitly enabled; no replacement velocity/acceleration is invented.
    """
    if len(values)!=len(JOINTS)*len(LIMIT_KEYS):
        raise PlanRejected("Incomplete live joint limits")
    lower=np.asarray(model.lower,dtype=float).copy()
    upper=np.asarray(model.upper,dtype=float).copy()
    if (lower.shape!=(len(JOINTS),) or upper.shape!=lower.shape
            or not np.isfinite(lower).all() or not np.isfinite(upper).all()
            or np.any(lower>=upper)):
        raise PlanRejected("Invalid live URDF joint position bounds")
    if not 0<velocity_scale<=1 or not 0<acceleration_scale<=1:
        raise PlanRejected("Motion scales must be in (0, 1]")
    velocity,acceleration,jerk=[],[],[]
    inherited=[]
    for i,j in enumerate(JOINTS):
        k=dict(zip(LIMIT_KEYS,values[i*len(LIMIT_KEYS):(i+1)*len(LIMIT_KEYS)]))
        def flag(key, optional=False):
            v=k[key]
            if optional and v.type==PT.PARAMETER_NOT_SET:
                return False
            if v.type!=PT.PARAMETER_BOOL:
                raise PlanRejected(f"{j}.{key}: missing or invalid Boolean limit flag")
            return bool(v.bool_value)
        def number(key, optional=False, positive=False):
            v=k[key]
            if optional and v.type==PT.PARAMETER_NOT_SET:
                return None
            if v.type==PT.PARAMETER_DOUBLE:
                n=float(v.double_value)
            elif v.type==PT.PARAMETER_INTEGER:
                n=float(v.integer_value)
            else:
                raise PlanRejected(f"{j}.{key}: missing or invalid numeric joint limit")
            if not math.isfinite(n) or (positive and n<=0.):
                raise PlanRejected(f"{j}.{key}: invalid numeric joint limit {n}")
            return n
        if not flag("has_velocity_limits") or not flag("has_acceleration_limits"):
            raise PlanRejected(f"{j}: enabled velocity/acceleration limits required")
        velocity.append(number("max_velocity",positive=True)*velocity_scale)
        acceleration.append(number("max_acceleration",positive=True)*acceleration_scale)

        # MoveIt's robot model loader applies each explicit position override
        # independently. Keep the URDF side wherever no override exists,
        # and never widen a URDF bound, even if a YAML override is wider.
        flag("has_position_limits",optional=True)
        lo=number("min_position",optional=True)
        hi=number("max_position",optional=True)
        if lo is None or hi is None:
            inherited.append(j)
        if lo is not None:
            lower[i]=max(lower[i],lo)
        if hi is not None:
            upper[i]=min(upper[i],hi)
        if lower[i]>=upper[i]:
            raise PlanRejected(f"{j}: incompatible URDF and MoveIt position bounds")
        jerk.append(number("max_jerk",positive=True) if flag("has_jerk_limits",optional=True) else np.inf)

    model.lower=lower
    model.upper=upper
    return np.asarray(velocity),np.asarray(acceleration),np.asarray(jerk),inherited

