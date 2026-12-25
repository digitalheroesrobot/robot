"""Recover live-compatible boundary derivatives from immutable AT4 samples.

Legacy AT4 files do not carry their original derivatives. This module only
proposes an alternative AT5 reconstruction, never changes any source sample,
and never certifies collision or actual hardware execution.
"""
import numpy as np
from scipy.interpolate import BPoly
from scipy.optimize import linprog
from AT5_Transfer_Optimization import _hulls
from Painting_Timing import PlanRejected


def needs_recovery(spline, end, limits):
    t=spline.x[-1] if end else spline.x[0]
    return (np.any(np.abs(spline(t,1))>limits[0]+1e-9)
            or np.any(np.abs(spline(t,2))>limits[1]+1e-9))


def _elevate(c):
    """Exact Bernstein degree elevation, without resampling other segments."""
    n=c.shape[0]-1
    w=np.arange(1,n+1,dtype=float)/(n+1)
    w=w.reshape((-1,)+(1,)*(c.ndim-1))
    return np.concatenate((c[:1],w*c[:-1]+(1-w)*c[1:],c[-1:]),axis=0)


def _replace(spline, left, right, derivatives):
    patch=BPoly.from_derivatives(spline.x[left:right+1],derivatives)
    c=spline.c.copy()
    while len(c)<6:c=_elevate(c)
    c[:,left:right]=patch.c
    return BPoly(c,spline.x)


def _derivatives(spline,left,right,q):
    t=spline.x[left:right+1]
    return np.stack((q[left:right+1],spline(t,1),spline(t,2)),axis=1)


def _optimized_patch(spline,q,left,right,at_start,at_end,model,paint_limits,live_limits,stop,margin):
    """Fix every original knot and optimize only nearby velocities/accelerations.

    The inner C2 join is pinned. Optimize the maximum normalized deviation
    from the original inferred derivatives, subject to subdivided Bernstein
    bounds on all local polynomials and the actual endpoint derivative limits.
    """
    d=_derivatives(spline,left,right,q)
    t=spline.x[left:right+1];duration=t[-1]-t[0]
    u=(t-t[0])/duration
    if np.min(np.diff(u))<1e-6:
        raise PlanRejected("Boundary fit has poorly conditioned sample clock")
    hulls=_hulls(u);n=len(u)
    v,acc,jerk=paint_limits
    lv,la,_=live_limits
    for j in range(q.shape[1]):
        stop()
        if not ((at_start and (abs(d[0,1,j])>lv[j] or abs(d[0,2,j])>la[j]))
                or (at_end and (abs(d[-1,1,j])>lv[j] or abs(d[-1,2,j])>la[j]))):
            continue
        # Scale about the first joint sample, with a local derivative scale
        # so small time intervals don't become large absolute LP variables.
        center=d[0,0,j]
        scale=max(np.max(np.abs(d[:,0,j]-center)),np.max(np.abs(d[:,1,j]))*duration,
                  np.max(np.abs(d[:,2,j]))*duration**2,1e-8)
        nominal=d[:,:,j].copy()
        nominal[:,0]=(nominal[:,0]-center)/scale
        nominal[:,1]*=duration/scale;nominal[:,2]*=duration**2/scale
        bounds=[]
        for i in range(n):
            bounds.append((nominal[i,0],nominal[i,0]))
            if (i==0 and not at_start) or (i==n-1 and not at_end):
                bounds.extend((x,x) for x in nominal[i,1:])
            else:
                endpoint=(i==0 and at_start) or (i==n-1 and at_end)
                vc=min(v[j],lv[j]*margin) if endpoint else v[j]
                ac=min(acc[j],la[j]*margin) if endpoint else acc[j]
                bounds.extend([(-vc*duration/scale,vc*duration/scale),
                               (-ac*duration**2/scale,ac*duration**2/scale)])
        bounds.append((0.,None))
        matrices=[];rhs=[]
        for order,lo,hi in (
            (0,(model.lower[j]-center)/scale,(model.upper[j]-center)/scale),
            (1,-v[j]*duration/scale,v[j]*duration/scale),
            (2,-acc[j]*duration**2/scale,acc[j]*duration**2/scale),
            (3,-jerk[j]*duration**3/scale,jerk[j]*duration**3/scale)):
            if not np.isfinite(lo) or not np.isfinite(hi):continue
            # Scale constraint rows by a uniform per-order bound, not by
            # the local position offset (limits are unchanged).
            normalization=max(abs(lo),abs(hi),1e-9)
            h=hulls[order]/normalization
            matrices.extend((np.c_[h,np.zeros(len(h))],np.c_[-h,np.zeros(len(h))]))
            rhs.extend((np.full(len(h),hi/normalization),np.full(len(h),-lo/normalization)))
        for i in range(n):
            for k,cap in ((1,v[j]),(2,acc[j])):
                # Minimize maximum deviation in fractions of configured limits.
                factor=scale/(duration**k*cap)
                row=np.zeros(3*n+1);row[3*i+k]=factor;row[-1]=-1.
                matrices.append(row[None]);rhs.append(np.array([nominal[i,k]*factor]))
                row=row.copy();row[3*i+k]*=-1
                matrices.append(row[None]);rhs.append(np.array([-nominal[i,k]*factor]))
        objective=np.zeros(3*n+1);objective[-1]=1.
        try:
            result=linprog(objective,A_ub=np.vstack(matrices),b_ub=np.concatenate(rhs),
                           bounds=bounds,method="highs-ipm",
                           options={"time_limit":2.,"primal_feasibility_tolerance":1e-9,
                                    "dual_feasibility_tolerance":1e-9})
        except (ValueError,RuntimeError) as exc:
            raise PlanRejected(f"Boundary fit solver rejected joint {j+1}: {exc}") from exc
        stop()
        if not result.success or result.x is None:
            raise PlanRejected(f"No bounded local boundary fit for joint {j+1} (LP status {result.status})")
        d[:,1,j]=result.x[1:3*n:3]*scale/duration
        d[:,2,j]=result.x[2:3*n:3]*scale/duration**2
        # Exact C2 joins, not approximate LP equality solutions.
        if not at_start:d[0,1:,j]=nominal[0,1:]*scale/np.array([duration,duration**2])
        if not at_end:d[-1,1:,j]=nominal[-1,1:]*scale/np.array([duration,duration**2])
    return _replace(spline,left,right,d)


def boundary_candidates(spline,q,model,paint_limits,live_limits,at_start,at_end,stop):
    """Yield progressively wider local reconstructions, not certificates."""
    n=len(q);v,a,_=live_limits
    # First preserve every inferred velocity when already in range and
    # change only the offending endpoint acceleration(s).
    for margin in (.99,.80,.50,0.):
        stop()
        candidate=spline
        for end,enabled in ((False,at_start),(True,at_end)):
            if not enabled:continue
            left,right=(n-2,n-1) if end else (0,1)
            d=_derivatives(candidate,left,right,q)
            i=-1 if end else 0
            for k,cap in ((1,v),(2,a)):
                bad=np.abs(d[i,k])>cap+1e-9
                # Leave already-valid components untouched; zero acceleration
                # is an alternate target, not a discontinuous clamp in motion.
                m=.99 if k==1 else margin
                d[i,k,bad]=np.sign(d[i,k,bad])*cap[bad]*m
            candidate=_replace(candidate,left,right,d)
        yield candidate,"local endpoint Hermite"
    # When a single interval cannot satisfy the paint envelope, vary local
    # derivatives on a short window. No source sample or clock is moved.
    for intervals in (3,6,12,20):
        stop()
        candidate=spline
        if at_start and at_end and 2*intervals>=n-1:
            ranges=[(0,n-1,True,True)]
        else:
            ranges=[]
            if at_start:ranges.append((0,min(intervals,n-1),True,False))
            if at_end:ranges.append((max(0,n-1-intervals),n-1,False,True))
        try:
            for left,right,start,end in ranges:
                candidate=_optimized_patch(candidate,q,left,right,start,end,model,paint_limits,live_limits,stop,.95)
        except PlanRejected:
            continue
        yield candidate,f"constrained local {intervals}-interval fit"
