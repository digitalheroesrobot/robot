"""Fixed-clock C2 transfer candidates, with bounded Bernstein optimization.

Only proposes numerical trajectories. The caller MUST check exact bounds
and every moving-scene collision sample before accepting any candidate.
"""
import math
from functools import lru_cache
import numpy as np
from scipy.interpolate import BPoly
from scipy.optimize import linprog
from Painting_Timing import PlanRejected


def boundary_check(a, b, duration, model, limits, *, limit_label="live"):
    """Necessary conditions independent of any path or waypoint clock."""
    v, acc, _ = limits
    for name, state in (("previous painting end", a), ("next painting start", b)):
        q, dq, ddq = state
        for label, value, lo, hi in (
            ("position", q, model.lower, model.upper),
            ("velocity", dq, -v, v),
            ("acceleration", ddq, -acc, acc),
        ):
            excess = np.maximum(lo-value, value-hi)
            if np.max(excess) > 1e-9:
                j = int(np.argmax(excess))
                raise PlanRejected(
                    f"Transfer boundary {name}: joint {j+1} {label} "
                    f"outside {limit_label} limit by {excess[j]:.6g}; "
                    "no exact C2 connection is possible without revising the painting boundary"
                )
    lower = np.max(np.abs(b[1]-a[1])/acc)
    if lower > duration+1e-9:
        raise PlanRejected(f"Transfer {duration:.6f}s shorter than acceleration lower bound {lower:.6f}s")
    # Integrate the acceleration envelope from each end. Necessary, not sufficient.
    delta = b[0]-a[0]
    for dq in (a[1], b[1]):
        if np.any(np.abs(delta-dq*duration) > .5*acc*duration**2+1e-9):
            raise PlanRejected(f"Transfer displacement incompatible with endpoint velocity and {limit_label} acceleration in assigned gap")


def resample_guide(nodes, velocity, count):
    """Resample by velocity-weighted path length, not MoveIt point index."""
    q = np.asarray(nodes, float)
    if q.ndim != 2 or q.shape[1] != 7 or len(q) < 2 or not np.isfinite(q).all():
        raise PlanRejected("Invalid transfer optimization guide")
    lengths = np.max(np.abs(np.diff(q, axis=0))/velocity, axis=1)
    keep = np.r_[True, lengths > 1e-8]
    q = q[keep]
    if len(q) == 1:
        return np.repeat(q, count, axis=0)
    lengths = np.max(np.abs(np.diff(q, axis=0))/velocity, axis=1)
    arc = np.r_[0., np.cumsum(lengths)]
    u = np.linspace(0., arc[-1], count)
    return np.column_stack([np.interp(u, arc, q[:,j]) for j in range(7)])


def _split(c):
    levels = [c]
    while len(levels[-1]) > 1:
        p = levels[-1]
        levels.append((p[:-1]+p[1:])*.5)
    return np.array([p[0] for p in levels]), np.array([p[-1] for p in levels[::-1]])


def _hulls(times):
    """Maps normalized-time q/v/a variables to subdivided Bernstein hulls."""
    return _cached_hulls(tuple(float(t) for t in times))


@lru_cache(maxsize=32)
def _cached_hulls(times):
    # Pure numerical matrices; no ROS, IK or collision state cached.
    times=np.asarray(times,float)
    n = len(times)
    eye = np.eye(3*n).reshape(n, 3, 3*n)
    poly = BPoly.from_derivatives(times, eye)
    result = []
    for order in range(4):
        rows = []
        for c in poly.derivative(order).c.transpose(1,0,2):
            for half in _split(c):
                rows.extend(_split(half))
        matrix=np.vstack(rows)
        matrix.setflags(write=False)
        result.append(matrix)
    return tuple(result)


def optimize_guide(nodes, a, b, duration, model, limits, stop, *,
                   count=7, tube=.15, warp=0.):
    """Minimize worst normalized dynamic load for each joint.

    Piecewise quintic Hermite with adjustable interior q/v/a; a box around
    the guide retains its homotopy only heuristically (collision checks are
    authoritative). A fixed-clock convex LP bounds all control polygons,
    including position, velocity, acceleration and configured jerk. Endpoints
    and their first two derivatives remain exact. No limit is increased.
    """
    v, acc, jerk = (np.asarray(x,float) for x in limits)
    guide = resample_guide(nodes, v, count)
    guide[0], guide[-1] = a[0], b[0]
    u = np.linspace(0.,1.,count)
    times = u + warp*u*(1.-u)
    hulls = _hulls(times)
    deriv = np.empty((count,3,7))
    for j in range(7):
        stop()
        # Normalize position and derivatives for conditioning. Variables
        # are q, dq/du and d²q/du², where u = seconds / duration.
        lo, hi = float(model.lower[j]), float(model.upper[j])
        radius = (hi-lo)/2
        center = (hi+lo)/2
        if not math.isfinite(radius) or radius <= 0:
            raise PlanRejected("Invalid joint position range for transfer optimization")
        if (lo<=a[0][j]<=hi and a[0][j]==b[0][j]
                and a[1][j]==a[2][j]==b[1][j]==b[2][j]==0.
                and np.all(guide[:,j]==a[0][j])):
            deriv[:,:,j]=0.
            deriv[:,0,j]=a[0][j]
            continue
        bounds = []
        for i in range(count):
            if i in (0,count-1):
                s = a if i==0 else b
                fixed = ((s[0][j]-center)/radius,
                         s[1][j]*duration/radius,
                         s[2][j]*duration**2/radius)
                bounds.extend((x,x) for x in fixed)
            else:
                qlo = max(lo, guide[i,j]-tube)
                qhi = min(hi, guide[i,j]+tube)
                if qlo>qhi:raise PlanRejected("Transfer guide outside joint range")
                bounds.extend([((qlo-center)/radius,(qhi-center)/radius),
                               (None,None),(None,None)])
        bounds.append((0.,1.))
        mats=[];rhs=[]
        pos=hulls[0]
        for sign in (-1.,1.):
            mats.append(np.column_stack((sign*pos,np.zeros(len(pos)))))
            rhs.append(np.ones(len(pos)))
        for order, cap in enumerate((v[j],acc[j],jerk[j]),1):
            if not np.isfinite(cap):continue
            if cap<=0:raise PlanRejected("Invalid dynamic limit for transfer optimization")
            rows=hulls[order]*radius/(duration**order*cap)
            for sign in (-1.,1.):
                mats.append(np.column_stack((sign*rows,-np.ones(len(rows)))))
                rhs.append(np.zeros(len(rows)))
        objective=np.zeros(3*count+1);objective[-1]=1.
        # IPM avoids the simplex re-inversion recovery used by some prior
        # optimizers. A failed or timed-out solve is only a rejected proposal.
        try:
            result=linprog(objective,A_ub=np.vstack(mats),b_ub=np.concatenate(rhs),
                           bounds=bounds,method="highs-ipm",
                           options={"time_limit":2., "primal_feasibility_tolerance":1e-9,
                                    "dual_feasibility_tolerance":1e-9})
        except (ValueError,RuntimeError) as exc:
            raise PlanRejected(f"Constrained transfer solver rejected joint {j+1}: {exc}") from exc
        stop()
        if not result.success or result.x is None:
            raise PlanRejected(f"No bounded transfer candidate for joint {j+1} (LP status {result.status})")
        d=result.x[:-1].reshape(count,3)*radius
        d[:,0]+=center; d[:,1]/=duration; d[:,2]/=duration**2
        deriv[:,:,j]=d
    # Pin exact derivatives (avoid solver rounding at the boundary).
    deriv[0],deriv[-1]=a,b
    return BPoly.from_derivatives(times*duration,deriv)
