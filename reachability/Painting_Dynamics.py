"""Bounded, acceleration-aware joint configuration optimization for stationary painting.

Numerical hypotheses are never execution certificates. The caller must validate
the exact retimed spline, source geometry and live planning scene.
"""
import time
import numpy as np
from scipy.interpolate import BSpline, make_interp_spline
from scipy.optimize import least_squares, brentq
from scipy.sparse import csr_matrix, bsr_matrix, kron, eye, vstack
from scipy.spatial.transform import Rotation
from Painting_Timing import PlanRejected, STANDARD_PAINT_SPEED_M_S, _profile
from Waypoint_Alternatives import pose_geometry, valid_replacement, axial_roll_deg
from Compute_Backend import get_backend, optimizer_fk_batch


def hole_corner_allowance(poses, max_deviation=.002, window=.008, min_angle_deg=20.):
    """Earlier-approved hole-only rounding: bounded, local and endpoint fixed.

    A caller must independently establish explicit HOLE provenance for every
    waypoint in the stroke. Pose-only CSVs alone do not grant this allowance.
    """
    xyz=np.asarray(poses,float)[:,:3]
    edges=np.diff(xyz,axis=0)
    length=np.linalg.norm(edges,axis=1)
    if len(xyz)<3 or np.any(length<1e-8):
        return np.zeros(len(xyz))
    arc=np.r_[0.,np.cumsum(length)]
    cosine=np.sum(edges[:-1]*edges[1:],axis=1)/(length[:-1]*length[1:])
    corners=arc[1:-1][cosine<np.cos(np.radians(min_angle_deg))]
    if not len(corners):
        return np.zeros(len(xyz))
    dist=np.min(np.abs(arc[:,None]-corners[None,:]),axis=1)
    allowance=max_deviation*np.clip(1.-dist/window,0.,1.)
    allowance[0]=allowance[-1]=0.
    return allowance


def ramp_derivative_factors(grid, length_time, ramp_fraction):
    """Chain-rule factors for spatial joint-spline derivatives.

    The parameter is TCP arc length divided by the requested cruise speed.
    Use the same start/end ramp as the controller retimer, with a nonempty
    constant-speed interval. This only guides the optimizer; the actual
    measured TCP path is independently retimed and certified.
    """
    ramp=length_time*ramp_fraction
    duration=length_time+ramp
    times=np.array([brentq(lambda t: float(_profile(t,duration,ramp,1.)[0])-x,
                          0.,duration) if 0.<x<length_time else
                    (0. if x<=0. else duration) for x in grid])
    _,v,a=_profile(times,duration,ramp,1.)
    return v,a


def optimize_configurations(model, targets, poses, seed, constraints, velocity,
                            acceleration, speed, tilt_deg, roll_limit,
                            stop=lambda: None, budget=20., *,
                            corner_allowance=None, candidate_validator=None,
                            branch_start=None, log=lambda _:None, strict_bore=False):
    """Try progressively more expressive, pose-prioritized whole-stroke fits.

    The initial successful fast optimizer remains unchanged. Adaptive fits
    use more local knots and stronger pose objectives; the optional final
    corner search applies only an explicitly supplied hole-only allowance.
    Every returned candidate must pass the unchanged geometry acceptance
    thresholds and optional exact numerical retiming validator.
    """
    poses=np.asarray(poses,float)
    n=len(targets)
    seed=np.asarray(seed,float)
    if n<4 or seed.shape!=(n,7) or poses.shape!=(n,7):
        raise PlanRejected("Too few distinct source configurations for smoothing")
    spacing=np.linalg.norm(np.diff(poses[:,:3],axis=0),axis=1)
    if min(spacing)<1e-8:
        raise PlanRejected("Degenerate TCP segment in dynamics optimization")
    if not np.isfinite(speed) or speed<=0:
        raise PlanRejected("Invalid painting speed")
    t=np.r_[0.,np.cumsum(spacing)/speed]
    # Higher cruise speed must not reduce spatial fit resolution. Use the
    # same control-point budget as the original 150 mm/s geometry fit.
    fit_time=t[-1]*max(1.,speed/STANDARD_PAINT_SPEED_M_S)
    base=min(n,max(4,int(np.ceil(fit_time/.10))+3),70)
    refined=min(n,max(base+4,2*base-3),100)
    dense=min(n,120)
    zero=np.zeros(n)
    allowance=zero if corner_allowance is None else np.asarray(corner_allowance,float)
    if (allowance.shape!=(n,) or not np.isfinite(allowance).all()
            or np.any(allowance<0.) or np.any(allowance>.002)
            or allowance[0]!=0. or allowance[-1]!=0.
            or any(allowance[i]>0. and target.row_index in constraints
                   for i,target in enumerate(targets))):
        raise PlanRejected("Invalid hole-only corner allowance")
    if strict_bore and (np.any(allowance) or any(t.row_index in constraints for t in targets)
                        or candidate_validator is None):
        raise PlanRejected("Strict bore requires exact geometry and numerical validation")
    stages=[("initial",base,False,1.,zero,0.),("refined",refined,True,4.,zero,0.),
            ("pose-priority",dense,True,12.,zero,0.)]
    if np.any(allowance>0):
        stages.append(("hole-corner",refined,True,6.,allowance,0.))
        if dense!=refined:
            stages.append(("hole-corner-refined",dense,True,8.,allowance,0.))
        stages.append(("hole-ramp-aware",refined,True,96.,allowance,.9))
        stages.append(("hole-ramp-dense",dense,True,192.,allowance,.9))
    deadline=time.monotonic()+budget
    errors=[]
    integrated_seed=seed
    for i,(label,count,adaptive,priority,radius,ramp_fraction) in enumerate(stages):
        stop()
        remaining=deadline-time.monotonic()
        if remaining<=0:
            break
        trial_deadline=time.monotonic()+remaining/(len(stages)-i)
        try:
            log(f"Optimization {label}: {count} spline control points; pose weight {priority:g}")
            q,corrected,distance=_optimize_once(model,targets,poses,seed,constraints,
                velocity,acceleration,speed,tilt_deg,roll_limit,stop,trial_deadline,
                count,adaptive,priority,radius,ramp_fraction,
                **({"strict_bore":True} if strict_bore else {}))
            if candidate_validator is not None:
                # A geometry-valid but timing-rejected candidate is a useful
                # initializer for the coupled natural-cubic optimization.
                integrated_seed=q.copy()
                candidate_validator(q,corrected,distance,radius)
            log(f"Optimization {label}: pose and numerical preflight accepted")
            return q,corrected,distance
        except (PlanRejected,TimeoutError) as exc:
            errors.append(f"{label}: {exc}")
            log(f"Optimization {errors[-1]}")
    # Explicit hole provenance is conveyed by the caller's allowance (even if
    # every radius is zero). Never grant this fallback to a surface stroke.
    if (not strict_bore and corner_allowance is not None and candidate_validator is not None
            and not any(t.row_index in constraints for t in targets)):
        def fit(initial, trial_speed, trial_acceleration, seconds):
            return _optimize_once(model,targets,poses,initial,constraints,
                velocity,trial_acceleration,trial_speed,tilt_deg,roll_limit,
                stop,time.monotonic()+seconds,dense,True,192.,allowance,.9)

        def integrated(initial, seconds):
            from Integrated_Painting import optimize_integrated_hole
            return optimize_integrated_hole(model,targets,poses,initial,
                velocity,acceleration,speed,roll_limit,allowance,stop=stop,
                budget=seconds,log=log,candidate_validator=candidate_validator)

        candidate=_recover_hole(model,poses,seed,integrated_seed,acceleration,
            speed,allowance,roll_limit,branch_start,fit,integrated,
            candidate_validator,stop,log,errors)
        if candidate is not None:
            return candidate
    raise PlanRejected("; ".join(errors) if errors else "Acceleration optimization budget exhausted")


def recover_strict_bore(model, targets, poses, seeds, velocity, acceleration,
                        speed, roll_limit, candidate_validator, stop=lambda:None,
                        log=lambda _:None, *, projection_budget=12., integrated_budget=25.):
    """Exact TCP/axis bore recovery; never grants legacy hole corner rounding.

    Smooth the redundant joint reference in arc length, reproject each knot
    with axial IK, then optionally optimize the actual FK-dependent timing.
    The mandatory caller validator owns numerical and live certification.
    """
    poses=np.asarray(poses,float)
    n=len(poses)
    if (not callable(candidate_validator) or n<4 or poses.shape!=(n,7)
            or len(targets)!=n or not np.isfinite(poses).all()):
        raise PlanRejected("Invalid strict bore recovery input")
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(poses[:,:3],axis=0),axis=1))]
    if np.any(np.diff(arc)<1e-8):
        raise PlanRejected("Degenerate strict bore source segment")
    rotation=Rotation.from_quat(poses[:,3:]).as_matrix()
    original=Rotation.from_quat([[t.qx,t.qy,t.qz,t.qw] for t in targets]).as_matrix()
    zero=np.zeros(n)
    errors=[]
    initials=[]
    for seed in seeds:
        seed=np.asarray(seed,float)
        if (seed.shape==(n,7) and np.isfinite(seed).all()
                and not any(np.max(np.abs(seed-x))<1e-5 for x in initials)):
            initials.append(seed.copy())
    if not initials:
        raise PlanRejected("Missing strict bore joint seeds")
    def check(q,corrected,distance,radius):
        # Every proposal, including the coupled optimizer, retains all original
        # TCPs and axes at the existing strict optimizer tolerance.
        if (q.shape!=(n,7) or not np.isfinite(q).all()
                or np.any(q<model.lower) or np.any(q>model.upper)
                or np.any(radius!=0.) or np.any(distance!=0.)):
            raise PlanRejected("Invalid strict bore candidate")
        exact=[]
        for i,joints in enumerate(q):
            stop()
            xyz,r,_,_=model.fk(joints)
            if (np.linalg.norm(xyz-poses[i,:3])>1e-5
                    or np.linalg.norm(r[:,2]-rotation[i,:,2])>1e-4
                    or abs(axial_roll_deg(original[i],r))>roll_limit+1e-6):
                raise PlanRejected(f"Strict bore waypoint {targets[i].row_index}: original TCP/axis/roll rejected")
            exact.append([*xyz,*Rotation.from_matrix(r).as_quat()])
        candidate_validator(q,np.asarray(exact),zero,zero)
    deadline=time.monotonic()+projection_budget
    projections=[]
    solve=getattr(model,"solve",None)
    if callable(solve):
        from scipy.ndimage import gaussian_filter1d
        uniform=np.linspace(0.,arc[-1],n)
        # Process a few whole-arc references rather than selecting each row's
        # independently nearest branch or smoothing across a missing source.
        for seed in initials:
            for width in (2.,5.):
                stop()
                if time.monotonic()>=deadline:break
                sampled=np.column_stack([np.interp(uniform,arc,seed[:,j]) for j in range(7)])
                smoothed=gaussian_filter1d(sampled,width,axis=0,mode="nearest")
                reference=np.column_stack([np.interp(arc,uniform,smoothed[:,j]) for j in range(7)])
                q=[]
                for i in range(n):
                    stop()
                    if time.monotonic()>=deadline:break
                    try:
                        item=solve(poses[i,:3],rotation[i],
                                   np.clip(reference[i],model.lower,model.upper),regularization=1e-6)
                    except (ValueError,np.linalg.LinAlgError):
                        break
                    if item is None:break
                    q.append(item[0])
                if len(q)!=n:continue
                q=np.asarray(q,float)
                try:
                    check(q,None,zero,zero)
                    log("Strict bore: projected smooth branch certified")
                    return q
                except (PlanRejected,TimeoutError) as exc:
                    errors.append(f"projected branch: {exc}")
                    log(errors[-1])
                    projections.append(q)
    # Rank initializers by physical joint motion at the requested speed; use
    # the best as a numerical proposal, not as a substitute for validation.
    dt=np.diff(arc)/speed
    def score(q):
        v=np.diff(q,axis=0)/dt[:,None]
        a=np.diff(v,axis=0)/(.5*(dt[:-1]+dt[1:]))[:,None]
        return max(np.max(abs(v)/velocity),np.max(abs(a)/acceleration))
    from Integrated_Painting import optimize_integrated_hole
    best=min([*initials,*projections],key=score)
    log("Strict bore: coupled exact-axis and actual FK-dependent timing recovery")
    try:
        q,_,_=optimize_integrated_hole(model,targets,poses,best,velocity,acceleration,
            speed,roll_limit,zero,stop=stop,budget=integrated_budget,log=log,
            candidate_validator=check,strict_bore=True)
        return q
    except (PlanRejected,TimeoutError) as exc:
        errors.append(str(exc))
    raise PlanRejected("Strict bore recovery not certified: "+"; ".join(errors))


def _recover_hole(model, poses, seed, integrated_seed, acceleration, speed,
                  allowance, roll_limit, branch_start, fit, integrated,
                  candidate_validator, stop, log, errors):
    """Hole-only recovery, preserving the original standard-speed sequence."""
    roundable=bool(np.any(allowance>0.))
    shaping_limits=np.minimum(acceleration,2.)
    if roundable and np.max(acceleration)>2.:
        try:
            log("Hole conservative seed: shaping at up to 2 rad/s², then validating actual limits")
            smooth,_,_=fit(seed,speed,shaping_limits,8.)
            integrated_seed=smooth
            q,corrected,distance=fit(smooth,speed,acceleration,8.)
            integrated_seed=q
            candidate_validator(q,corrected,distance,allowance)
            log("Hole conservative seed: numerical preflight accepted")
            return q,corrected,distance
        except (PlanRejected,TimeoutError) as exc:
            errors.append(f"conservative seed: {exc}")
            log(errors[-1])
    high_speed=speed>STANDARD_PAINT_SPEED_M_S
    try:
        log("Integrated hole optimization: actual FK chord lengths and controller timing")
        return integrated(integrated_seed,45. if high_speed else 30.)
    except (PlanRejected,TimeoutError) as exc:
        errors.append(str(exc))
    if high_speed and roundable:
        def shape(initial):
            # This nominal speed is used ONLY to shape the numerical seed.
            return fit(initial,STANDARD_PAINT_SPEED_M_S,shaping_limits,15.)[0]
        return _recover_high_speed_hole(model,poses,seed,integrated_seed,
            roll_limit,branch_start,shape,integrated,stop,log,errors)
    return None


def _recover_high_speed_hole(model, poses, seed, integrated_seed, roll_limit,
                             branch_start, shape, integrated, stop, log, errors):
    """Extra high-speed initialization; never invoked at 150 mm/s or below."""
    stop()
    try:
        log("High-speed hole recovery: conservative 150 mm/s geometric seed; final target unchanged")
        return integrated(shape(seed),40.)
    except (PlanRejected,TimeoutError) as exc:
        errors.append(f"high-speed conservative restart: {exc}")
        log(errors[-1])

    # Complete alternative routes are numerical initializers only. The
    # integrated solver must certify at the original requested speed.
    if not callable(getattr(model,"candidates",None)):
        return None
    from types import SimpleNamespace
    deadline=time.monotonic()+30.
    def bounded_stop():
        stop()
        if time.monotonic()>deadline:
            raise TimeoutError("Alternative IK seed budget exhausted")
    selected=[SimpleNamespace(**dict(zip("x y z qx qy qz qw".split(),p))) for p in poses]
    try:
        alternate=model.candidates(selected,seed[0] if branch_start is None else branch_start,
                                    count=32,roll_limit=roll_limit,stop=bounded_stop,log=log)
    except (PlanRejected,TimeoutError) as exc:
        errors.append(f"alternative IK seed search: {exc}")
        return None
    seen=[seed,integrated_seed]
    for path in alternate:
        branch=np.asarray([item[0] for item in path],float)
        if branch.shape!=seed.shape or any(np.max(np.abs(branch-q))<.05 for q in seen):
            continue
        if len(seen)>=4:
            break
        seen.append(branch)
        stop()
        try:
            log("High-speed hole recovery: alternate complete axial IK branch")
            try:
                branch=shape(branch)
            except (PlanRejected,TimeoutError) as exc:
                log(f"Alternative branch shaping rejected: {exc}; using original seed")
            return integrated(branch,40.)
        except (PlanRejected,TimeoutError) as exc:
            errors.append(f"alternate high-speed branch: {exc}")
            log(errors[-1])
    return None


def sparse_pose_jacobian(basis, rows, derivatives):
    """Exact nonzero 7x7 spline blocks, rather than a dense four-axis tensor."""
    if not np.isfinite(derivatives).all() or not np.isfinite(basis.data).all():
        dense=derivatives[:,None,:, :]*basis.toarray()[:,:,None,None]
        return csr_matrix(dense.transpose(0,2,1,3).reshape(basis.shape[0]*7,basis.shape[1]*7))
    blocks=derivatives[rows]*basis.data[:,None,None]
    out=bsr_matrix((blocks,basis.indices,basis.indptr),
                   shape=(basis.shape[0]*7,basis.shape[1]*7)).tocsr()
    out.eliminate_zeros()
    return out


def project_strict_bore_knots(model, poses, q, stop=lambda:None, budget=4.):
    """Repair soft-fit residuals with local axial IK; no tolerance relaxation.

    The subsequent full timing, geometry and live scene checks remain mandatory.
    """
    q=np.asarray(q,float).copy()
    poses=np.asarray(poses,float)
    rotation=Rotation.from_quat(poses[:,3:]).as_matrix()
    deadline=time.monotonic()+budget
    for i, joints in enumerate(q):
        stop()
        p,r,_,_=model.fk(joints)
        if (np.linalg.norm(p-poses[i,:3])<=1e-5
                and np.linalg.norm(r[:,2]-rotation[i,:,2])<=1e-4):
            continue
        if time.monotonic()>=deadline:
            raise PlanRejected("Exact bore projection budget exhausted")
        item=model.solve(poses[i,:3],rotation[i],joints,regularization=1e-6)
        if item is None:
            raise PlanRejected(f"Exact bore projection failed at knot {i+1}")
        candidate=np.asarray(item[0],float)
        if (candidate.shape!=(7,) or not np.isfinite(candidate).all()
                or np.any(candidate<model.lower) or np.any(candidate>model.upper)):
            raise PlanRejected(f"Exact bore projection outside joint bounds at knot {i+1}")
        p,r,_,_=model.fk(candidate)
        if (np.linalg.norm(p-poses[i,:3])>1e-5
                or np.linalg.norm(r[:,2]-rotation[i,:,2])>1e-4):
            raise PlanRejected(f"Exact bore projection violates original pose at knot {i+1}")
        q[i]=candidate
    return q


def _optimize_once(model,targets,poses,seed,constraints,velocity,acceleration,
                   speed,tilt_deg,roll_limit,stop,deadline,count,adaptive,
                   priority,allowance,ramp_fraction=0., *, strict_bore=False):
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
    if adaptive and count==n:
        # Interpolatory, nonuniform knot vector even for clustered source rows.
        knots=make_interp_spline(t,np.zeros(n),k=3).t
    elif adaptive:
        interior=np.interp(np.linspace(0.,n-1,count-2)[1:-1],np.arange(n),t)
        knots=np.r_[[0.]*4,interior,[t[-1]]*4]
    else:
        knots=np.r_[[0.]*4,np.linspace(0,t[-1],count-2)[1:-1],[t[-1]]*4]
    basis=BSpline(knots,np.eye(count),3)
    B=basis(t)
    sparse_basis=csr_matrix(B)
    block_rows=np.repeat(np.arange(n),np.diff(sparse_basis.indptr))
    backend=get_backend()
    grid=np.unique(np.r_[t,np.linspace(0,t[-1],max(4,count*4))])
    D=basis(grid,1); A=basis(grid,2)
    if ramp_fraction:
        v,a=ramp_derivative_factors(grid,t[-1],ramp_fraction)
        A=A*v[:,None]**2+D*a[:,None]
        D=D*v[:,None]
    ref=selected_r[:,:,2]
    axis0=original_r[:,:,2]
    max_cos=np.cos(np.radians(tilt_deg))
    lo=model.lower+1e-7; hi=model.upper-1e-7
    c=np.clip(np.linalg.lstsq(B,seed,rcond=None)[0],lo,hi)
    fixed=np.zeros((count,7),dtype=bool)
    if adaptive:
        # A clamped basis interpolates its first and last control point.
        # Retain exact feasible pose-only endpoints rather than trading them
        # against an interior acceleration residual. Other joints remain free.
        for i,k in ((0,0),(n-1,count-1)):
            if valid_surface[i]:
                continue
            q0=np.clip(seed[i],model.lower,model.upper)
            def endpoint_ok(q):
                p,r,_,_=model.fk(q)
                return (np.linalg.norm(p-poses[i,:3])<=1e-5
                        and np.linalg.norm(r[:,2]-ref[i])<=1e-4
                        and abs(axial_roll_deg(original_r[i],r))<=roll_limit+1e-6)
            if not endpoint_ok(q0) and callable(getattr(model,"solve",None)):
                sol=model.solve(poses[i,:3],selected_r[i],q0,regularization=1e-6)
                if sol is not None:
                    q0=sol[0]
            if endpoint_ok(q0):
                fixed[k]=True
                c[k]=q0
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
        p,rotations,jp,ja=optimizer_fk_batch(model,q,backend,stop)
        axis=rotations[:,:,2]
        error=p+distance[:,None]*axis-hits
        j_error=jp+distance[:,None,None]*ja
        aim=error*(priority/.000025)
        j_aim=j_error*(priority/.000025)
        # A soft centre preference plus a steep radial barrier in the approved
        # local hole corridor. Final acceptance independently checks the true
        # radius, so the barrier cannot authorize excessive displacement.
        for i in np.flatnonzero(allowance>0.):
            radius=max(0.,allowance[i]-min(.0001,allowance[i]*.20))
            norm=float(np.linalg.norm(error[i]))
            gain=priority/.000025
            aim[i]=error[i]*100.
            j_aim[i]=j_error[i]*100.
            if norm>radius and norm>1e-15:
                e=error[i]
                jac=(1.-radius/norm)*np.eye(3)+radius*np.outer(e,e)/norm**3
                aim[i]+=gain*(1.-radius/norm)*e
                j_aim[i]+=gain*jac@j_error[i]
        # Exact spray direction where there is no recorded surface. Otherwise
        # allow the approved tilt cone and prefer the existing direction.
        weight=np.where(valid_surface,2.,20000.*priority)
        axis_error=(axis-ref)*weight[:,None]
        j_axis=ja*weight[:,None,None]
        tilt_error=max_cos-np.sum(axis0*axis,axis=1)
        active=valid_surface & (tilt_error>0)
        cone=np.where(active,tilt_error*20000.,0.)
        j_cone=-np.einsum('ni,nij->nj',axis0,ja)*active[:,None]*20000.
        j_pose=np.concatenate((j_aim,j_axis,j_cone[:,None,:]),axis=1)
        j_pose=sparse_pose_jacobian(sparse_basis,block_rows,j_pose)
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
    free=~fixed.ravel()
    base=c.ravel()
    def expand(x):
        full=base.copy()
        full[free]=x
        return full
    try:
        fit=least_squares(lambda x:evaluate(expand(x))[0],base[free],
                          jac=lambda x:evaluate(expand(x))[1][:,free],
                          bounds=(np.tile(lo,count)[free],np.tile(hi,count)[free]),
                          max_nfev=60,ftol=1e-6,xtol=1e-7,gtol=1e-6)
        flat=expand(fit.x)
    except TimeoutError:
        if "x" not in cache:
            raise
        # A bounded trial may have found a feasible iterate before the
        # numerical solver converged. It still faces all hard checks below.
        flat=cache["x"]
    q=B@flat.reshape(count,7)
    if strict_bore:
        q=project_strict_bore_knots(model,poses,q,stop)
    corrected=[]
    for i,(target,joints) in enumerate(zip(targets,q)):
        p,r,_,_=model.fk(joints)
        if valid_surface[i]:
            if valid_replacement(model,joints,distance[i],hits[i],original_r[i],
                                 constraints[target.row_index],tilt_deg) is None:
                raise PlanRejected(f"Optimized waypoint {target.row_index}: surface or tilt constraint")
        else:
            ep=float(np.linalg.norm(p-poses[i,:3]))
            ea=float(np.linalg.norm(r[:,2]-ref[i]))
            limit=max(1e-5,allowance[i])
            if ep>limit or ea>1e-4:
                raise PlanRejected(f"Optimized waypoint {target.row_index}: original TCP/spray axis; "
                                   f"TCP error {ep*1000:.4f} mm (max {limit*1000:.4f}); "
                                   f"axis chord {ea:.6g} (max 0.0001)")
        if abs(axial_roll_deg(original_r[i],r))>roll_limit+1e-6:
            raise PlanRejected(f"Optimized waypoint {target.row_index}: approved roll limit")
        corrected.append([*p,*Rotation.from_matrix(r).as_quat()])
    return q,np.asarray(corrected),distance
