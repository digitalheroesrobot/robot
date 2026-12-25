"""Bounded sparse recovery for complete exterior surface strokes.

The numerical objective uses the actual requested constant cruise and FK
chord lengths. It can change redundant joint configurations and approved
nozzle tilt, never the original hit points, standoff limits, or speed.
All candidates require independent dense geometry, timing and live checks.
"""
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import CubicSpline
from scipy.sparse import block_diag, csr_matrix, eye, kron, vstack
from scipy.spatial.transform import Rotation, Slerp
from Compute_Backend import get_backend, optimizer_fk_batch
from Waypoint_Alternatives import (AIM_TOL_M, MAX_FIXED_X_TILT_DEG, pose_geometry,
                                  valid_replacement, axial_roll_deg)
from Painting_Timing import PlanRejected


def chord_dynamics(q, xyz, jp, speed):
    """Nonuniform cruise finite differences and exact FK chord chain rule.

    Returns proposal velocity/acceleration and sparse Jacobians. Unlike a
    fixed reference clock, this differentiates the changing nozzle lengths.
    No finite-difference estimate is used as a final dynamic certificate.
    """
    n=len(q)
    edge=np.diff(xyz,axis=0)
    length=np.linalg.norm(edge,axis=1)
    if not np.isfinite(length).all() or np.min(length)<1e-8:
        raise PlanRejected("Degenerate TCP chord in surface recovery")
    dt=length/speed
    vel=np.diff(q,axis=0)/dt[:,None]
    # Derivative of each local time interval with respect to its two knots.
    unit=edge/length[:,None]
    dl=-np.einsum("ni,nij->nj",unit,jp[:-1])/speed
    dr=np.einsum("ni,nij->nj",unit,jp[1:])/speed
    identity=np.eye(7)
    vl=(-identity[None,:,:]-vel[:,:,None]*dl[:,None,:])/dt[:,None,None]
    vr=(identity[None,:,:]-vel[:,:,None]*dr[:,None,:])/dt[:,None,None]
    def sparse_blocks(blocks):
        # Each residual depends on 2 or 3 adjacent seven-joint knots.
        m,k=blocks.shape[:2]
        rows=np.broadcast_to(np.arange(m*7).reshape(m,1,7,1),(m,k,7,7))
        cols=np.broadcast_to((np.arange(m)[:,None]+np.arange(k)[None,:])[:,:,None,None]*7+
                             np.arange(7)[None,None,None,:],(m,k,7,7))
        return csr_matrix((blocks.ravel(),(rows.ravel(),cols.ravel())),shape=(m*7,n*7))
    jv=sparse_blocks(np.stack((vl,vr),axis=1))
    h=.5*(dt[:-1]+dt[1:])
    acc=np.diff(vel,axis=0)/h[:,None]
    al=(-vl[:-1]-.5*acc[:,:,None]*dl[:-1,None,:])/h[:,None,None]
    am=(vl[1:]-vr[:-1]-.5*acc[:,:,None]*(dr[:-1]+dl[1:])[:,None,:])/h[:,None,None]
    ar=(vr[1:]-.5*acc[:,:,None]*dr[1:,None,:])/h[:,None,None]
    ja=sparse_blocks(np.stack((al,am,ar),axis=1))
    return vel,acc,jv,ja


def curvature_clock(points, *, gain=2.5):
    """Allocate more TCP arc distance near sharp source turns.

    This is a *proposal* clock in metres, not a timing override. The sum
    remains the original length. The eventual FK path is retimed at the
    unchanged cruise and must retain all original source witnesses.
    """
    xyz=np.asarray(points,float)
    edge=np.diff(xyz,axis=0)
    length=np.linalg.norm(edge,axis=1)
    if len(length)<3 or not np.isfinite(length).all() or np.min(length)<1e-8:
        raise PlanRejected("Degenerate surface curvature clock")
    tangent=edge/length[:,None]
    turn=np.arccos(np.clip(np.sum(tangent[:-1]*tangent[1:],axis=1),-1.,1.))
    # Smooth support around each vertex: adjacent two edges get the
    # greatest arc allowance; smoothly taper the redistribution.
    score=np.zeros(len(length))
    for offset,weight in ((0,1.),(1,.65),(2,.3),(3,.1)):
        for shift in (-offset,offset+1):
            idx=np.arange(len(turn))+shift
            ok=(idx>=0)&(idx<len(length))
            np.maximum.at(score,idx[ok],weight*np.sin(turn[ok]/2.)**2)
    desired=length*(1.+gain*score)
    return desired*(length.sum()/desired.sum()), turn


def curvature_pose_seed(hits, rotations, distances, reference, desired, tilt_deg):
    """Smooth the nozzle guide, not the spray-hit polyline.

    Solve a regularized Cartesian guide in the nonuniform proposed arc
    parameter, then project each point onto its original standoff sphere.
    All source hits remain exact. The guide is only an IK initializer;
    it is neither a collision check nor an accepted trajectory.
    """
    n=len(hits)
    clock=np.r_[0.,np.cumsum(desired)]
    scale=float(np.median(desired))
    dt=np.diff(clock)/scale
    # Curvature of a nonuniform piecewise-linear position guide.
    a=2./((dt[:-1]+dt[1:])*dt[:-1])
    c=2./((dt[:-1]+dt[1:])*dt[1:])
    i=np.arange(n-2)
    D=csr_matrix((np.r_[a,-a-c,c],(np.tile(i,3),np.r_[i,i+1,i+2])),shape=(n-2,n))
    from scipy.sparse.linalg import spsolve
    # Balance smoothing and proximity to the already selected positions.
    # Project onto each original hit sphere and permitted tilt cone.
    guide=spsolve(eye(n,format="csr")+8.*(D.T@D),reference[:,:3])
    original_axis=rotations[:,:,2]
    v=hits-guide; norm=np.linalg.norm(v,axis=1)
    axis=np.divide(v,norm[:,None],out=original_axis.copy(),where=norm[:,None]>1e-12)
    dot=np.clip(np.einsum("ni,ni->n",axis,original_axis),-1.,1.)
    tangent=axis-dot[:,None]*original_axis
    tangent_norm=np.linalg.norm(tangent,axis=1)
    tangent=np.divide(tangent,tangent_norm[:,None],out=np.zeros_like(tangent),where=tangent_norm[:,None]>1e-12)
    angle=np.minimum(np.arccos(dot),np.radians(max(0.,tilt_deg-.1)))
    axis=np.cos(angle)[:,None]*original_axis+np.sin(angle)[:,None]*tangent
    # Opposite/undefined direction: retain the selected original axis.
    axis[tangent_norm<=1e-12]=original_axis[tangent_norm<=1e-12]
    p=hits-distances[:,None]*axis
    return p,axis


def task_space_surface_guide(hits, rotations, distances, desired, speed, tilt_deg,
                             stop=lambda:None, *, budget=5.):
    """Task-space arc allocation on exact standoff spheres.

    The two tangent coordinates per source hit describe nozzle tilt, not a
    modified hit point. Fit the geometric arc allocation and smooth both
    TCP and spray-axis derivatives before solving the arm. This is a
    numerical initializer only; the source geometry and motion validators
    remain authoritative.
    """
    n=len(hits)
    hits=np.asarray(hits,float); rotations=np.asarray(rotations,float)
    distances=np.asarray(distances,float); desired=np.asarray(desired,float)
    if (n<4 or desired.shape!=(n-1,) or np.min(desired)<=1e-8 or
            not np.isfinite(desired).all() or not np.isfinite(speed) or speed<=0):
        raise PlanRejected("Invalid task-space guide clock")
    dt=desired/speed
    h=.5*(dt[:-1]+dt[1:])
    # Nonuniform clock differentiation operators. Sparse block products
    # provide exact derivatives of the nozzle/axis residuals.
    i=np.arange(n-2)
    a=1./(dt[:-1]*h); c=1./(dt[1:]*h)
    D=csr_matrix((np.r_[a,-a-c,c],(np.tile(i,3),np.r_[i,i+1,i+2])),shape=(n-2,n))
    D3=kron(D,eye(3),format="csr")
    limit=np.tan(np.radians(max(0.,tilt_deg-.1)))/np.sqrt(2.)
    zero=np.zeros((n,2))
    if limit<=1e-8:
        axis=rotations[:,:,2]
        return hits-distances[:,None]*axis,axis
    lo=np.full(n*2,-limit);hi=np.full(n*2,limit)
    # Keep original start/end tilt (a conservative initializer constraint).
    lo[:2]=lo[-2:]=-1e-8;hi[:2]=hi[-2:]=1e-8
    deadline=time.monotonic()+budget
    cache={}
    def evaluate(flat):
        stop()
        if time.monotonic()>deadline:raise TimeoutError("Task-space guide budget")
        if 'x' in cache and np.array_equal(flat,cache['x']):return cache['r'],cache['j']
        u=np.c_[flat.reshape(n,2),np.ones(n)]
        norm=np.linalg.norm(u,axis=1)
        local=u/norm[:,None]
        axis=np.einsum("nij,nj->ni",rotations,local)
        # d(normalize(u))/du for the two tangent coordinates.
        jac_local=(np.eye(3)[None,:,:]-local[:,:,None]*local[:,None,:])/norm[:,None,None]
        ja=rotations@jac_local[:,:,:2]
        p=hits-distances[:,None]*axis
        jp=-distances[:,None,None]*ja
        edge=np.diff(p,axis=0); length=np.linalg.norm(edge,axis=1)
        if np.min(length)<1e-10:raise PlanRejected("Degenerate task-space guide")
        directed=edge/length[:,None]
        jl=-np.einsum('ni,nij->nj',directed,jp[:-1])
        jr=np.einsum('ni,nij->nj',directed,jp[1:])
        row=np.repeat(np.arange(n-1),2);col=np.arange(2*(n-1))
        Jlength=csr_matrix((np.r_[jl.ravel(),jr.ravel()],
            (np.r_[row,row],np.r_[col,col+2])),shape=(n-1,2*n))
        Jp=block_diag(list(jp),format='csr')
        Jaxis=block_diag(list(ja),format='csr')
        r=np.r_[4000.*(length-desired),1.5*(D@p).ravel(),
                .08*(D@axis).ravel(),4.*flat]
        jac=vstack((4000.*Jlength,1.5*(D3@Jp),.08*(D3@Jaxis),4.*eye(2*n)),format='csr')
        cache.update(x=flat.copy(),r=r,j=jac)
        return r,jac
    x=zero.ravel()
    try:
        fit=least_squares(lambda z:evaluate(z)[0],x,jac=lambda z:evaluate(z)[1],
            bounds=(lo,hi),max_nfev=150,ftol=1e-7,gtol=1e-7,xtol=1e-7,x_scale='jac')
        x=fit.x
    except TimeoutError:
        stop()  # Propagate external cancellation; only the guide budget is recoverable.
        x=cache.get('x',x)
    u=np.c_[x.reshape(n,2),np.ones(n)]
    u/=np.linalg.norm(u,axis=1)[:,None]
    axis=np.einsum("nij,nj->ni",rotations,u)
    return hits-distances[:,None]*axis,axis


def surface_dynamics_candidates(model,targets,reference,seed,constraints,velocity,
                                acceleration,speed,tilt_deg,roll_limit,stop=lambda:None,
                                *,budget=18.,interior=True,curvature=False,task_space=False,adaptive_window=None,adaptive_cap=.350,clock_out=None,log=lambda _:None):
    """Generate whole-stroke alternatives without the dense 80-row SLSQP cap.

    Optimize original hits at source knots and between knots, minimize
    dynamic demand at the *requested* speed and warm-start later trials.
    This fallback is not a variable-speed planner. The caller must check
    every source hit and selected-pose corridor, exact controller polynomial,
    live collisions, and the approach before admitting any candidate.
    """
    reference=np.asarray(reference,float); seed=np.asarray(seed,float)
    curvature=curvature or task_space
    adaptive=adaptive_window is not None
    n=len(targets)
    v,a=np.asarray(velocity,float),np.asarray(acceleration,float)
    if (not 4<=n<=512 or reference.shape!=(n,7) or seed.shape!=(n,7)
            or not np.isfinite(reference).all() or not np.isfinite(seed).all()
            or not np.isfinite(speed) or speed<=0.
            or any(x.shape!=(7,) or not np.isfinite(x).all() or np.any(x<=0) for x in (v,a))
            or not 0<=tilt_deg<=MAX_FIXED_X_TILT_DEG or not 0<=roll_limit<=180.
            or any(t.row_index not in constraints for t in targets)):
        return
    original=[pose_geometry(t,constraints[t.row_index]) for t in targets]
    hits=np.asarray([p for p,_ in original]); rotation=Rotation.from_matrix([r for _,r in original])
    selected=Rotation.from_quat(reference[:,3:]).as_matrix()
    dist=np.einsum('ni,ni->n',hits-reference[:,:3],selected[:,:,2])
    for i,t in enumerate(targets):
        stop()
        c=constraints[t.row_index]
        if not c.minimum_m-AIM_TOL_M<=dist[i]<=c.maximum_m+AIM_TOL_M:return
        dist[i]=np.clip(dist[i],c.minimum_m,c.maximum_m)
    # Include source and interior linear-joint witnesses in the fit itself;
    # they are rechecked at full sampling density by the caller.
    # More interior witnesses near turns, where cubic interpolation can
    # cut a corner even though both end poses are valid.
    subdivisions=np.full(n-1,4,dtype=int)
    if curvature or adaptive:
        try: _,source_turns=curvature_clock(hits)
        except PlanRejected:return
        if curvature and np.max(source_turns)<np.radians(20.):return
        for i in np.flatnonzero(source_turns>=np.radians(20.)):
            subdivisions[max(0,i-1):min(n-1,i+3)]=8
    fractions=[np.arange(k,dtype=float)/k for k in subdivisions]
    edges=np.r_[np.repeat(np.arange(n-1),subdivisions),n-2]
    frac=np.r_[np.concatenate(fractions),1.]
    u=frac[:,None]; m=len(edges)
    B=csr_matrix((np.r_[1.-frac,frac],(np.tile(np.arange(m),2),
                          np.r_[edges,edges+1])),shape=(m,n))
    T=kron(B,eye(7),format='csr')
    h=hits[edges]*(1-u)+hits[edges+1]*u
    d=dist[edges]*(1-frac)+dist[edges+1]*frac
    orig_axis=np.vstack([Slerp([0.,1.],rotation[i:i+2])(fractions[i]).as_matrix()[:,:,2]
                         for i in range(n-1)]+[rotation[-1].as_matrix()[None,:,2]])
    source_idx=np.r_[0,np.cumsum(subdivisions)]
    ref_axis=selected[:,:,2]
    ref_len=float(np.linalg.norm(np.diff(reference[:,:3],axis=0),axis=1).sum())
    if ref_len<=1e-8:return
    if curvature:
        desired,turns=curvature_clock(hits,gain=3. if task_space else 2.5)
        desired*=ref_len/desired.sum()
        if np.max(turns)<np.radians(20.):return
        log(f"Curvature-aware surface search: {np.count_nonzero(turns>=np.radians(20.))} sharp turns; fixed cruise {speed*1000:.3f} mm/s")
    lower=np.asarray(model.lower,float); upper=np.asarray(model.upper,float)
    # A knot exactly on a limit can be legal, but even very small cubic
    # excursions then fail. Move the *search* away from active limits,
    # not the authoritative limits or the accepted source geometry.
    margin=np.minimum(.01,.005*(upper-lower))
    active=np.min(np.minimum(seed-lower,upper-seed),axis=0)<2.*margin
    padding=margin*active if interior else np.zeros(7)
    if np.any(padding):
        log("Sparse surface search: interior clearance on joints "+
            ", ".join(str(i+1) for i in np.flatnonzero(active)))
    lo=np.tile(lower+padding,n); hi=np.tile(upper-padding,n)
    x=np.clip(seed.ravel(),lo,hi)
    deadline=time.monotonic()+budget
    guide_target=None
    if curvature and callable(getattr(model,"solve",None)):
        if task_space:
            try:
                guide,axis=task_space_surface_guide(hits,rotation.as_matrix(),dist,desired,speed,tilt_deg,
                                                   stop,budget=min(5.,budget*.15))
            except (PlanRejected,ValueError,np.linalg.LinAlgError) as exc:
                log(f"Task-space guide rejected: {exc}")
                return
            guide_target=guide.copy()
            log("Task-space surface guide: exact standoff spheres and curvature clock; pending arm fit")
        else:
            guide,axis=curvature_pose_seed(hits,rotation.as_matrix(),dist,reference,desired,tilt_deg)
        # Align the original selected frame with the new proposed spray
        # direction by the shortest rotation; leave roll to redundant IK.
        base=selected[:,:,2]
        cross=np.cross(base,axis); size=np.linalg.norm(cross,axis=1)
        angle=np.arctan2(size,np.clip(np.sum(base*axis,axis=1),-1.,1.))
        rv=np.divide(cross,size[:,None],out=np.zeros_like(cross),where=size[:,None]>1e-12)*angle[:,None]
        guide_rotation=Rotation.from_rotvec(rv).as_matrix()@selected
        fitted=x.reshape(n,7).copy()
        until=min(deadline,time.monotonic()+min(8.,budget*.2))
        count=0
        for i in range(n):
            stop()
            if time.monotonic()>=until:break
            result=model.solve(guide[i],guide_rotation[i],fitted[i])
            if task_space and result is None and i:
                result=model.solve(guide[i],guide_rotation[i],fitted[i-1])
            if result is not None:
                fitted[i]=result[0];count+=1
        if count==n:
            x=np.clip(fitted.ravel(),lo,hi)
            log(f"Curvature-aware nozzle guide: {count}/{n} IK seeds; pending joint optimization")
        else:log(f"Curvature-aware nozzle guide: {count}/{n} IK seeds; retaining original branch")
    backend=get_backend()
    reg=eye(n*7,format='csr')*.02
    seen=[]
    cos_limit=np.cos(np.radians(max(0.,tilt_deg-.05)))
    for trial,weight in enumerate((1.,3.,8.)):
        stop()
        remaining=deadline-time.monotonic()
        if remaining<=0:break
        until=time.monotonic()+remaining/(3-trial)
        cache={}
        cubic=None
        spline_acc=None
        if trial or curvature or adaptive:
            # Rebuild the proposal clock from the latest actual FK chords.
            # Collocate cubic samples as well as the straight joint-edge
            # witnesses. Keeping both avoids a source-only fit that passes
            # at all knots but cuts inside the surface at a sharp turn.
            p_ref,_,_,_=optimizer_fk_batch(model,x.reshape(n,7),backend,stop)
            lengths=np.linalg.norm(np.diff(p_ref,axis=0),axis=1)
            if np.min(lengths)>1e-8:
                # First fit uses the curvature-informed target arc clock;
                # subsequent fits rebuild it from the actual candidate TCP.
                if adaptive:
                    from Painting_Timing import exterior_proposal_clock
                    try:clock=exterior_proposal_clock(x.reshape(n,7),p_ref,v,a,adaptive_window,adaptive_cap,stop)
                    except PlanRejected as exc:
                        log(str(exc));return
                    bc=((1,np.zeros(n)),(1,np.zeros(n)))
                else:
                    clock=np.r_[0.,np.cumsum(desired if curvature and trial==0 else lengths)]
                    bc='natural'
                lengths=np.diff(clock)
                middle=np.flatnonzero((frac>0.)&(frac<1.))
                eidx=edges[middle];f=frac[middle]
                basis=CubicSpline(clock,np.eye(n),axis=0,bc_type=bc)(
                    clock[eidx]+f*lengths[eidx])
                # Dropping tiny remote basis entries affects only the fit
                # heuristic; no approximation reaches hard validation.
                basis[np.abs(basis)<1e-7]=0.
                cubic=(csr_matrix(basis),eidx)
                if curvature or adaptive:
                    spline_basis=CubicSpline(clock,np.eye(n),axis=0,bc_type=bc)
                    # Penalize actual natural-spline curvature at knots and
                    # midpoints, rather than just a finite difference proxy.
                    sample=np.sort(np.r_[clock,(clock[1:]+clock[:-1])*.5])
                    acc_basis=spline_basis(sample,2)*(1. if adaptive else speed**2)
                    acc_basis[np.abs(acc_basis)<1e-7]=0.
                    spline_acc=kron(csr_matrix(acc_basis),eye(7),format='csr')
        def check():
            stop()
            if time.monotonic()>until:raise TimeoutError("Sparse surface trial budget")
        def evaluate(flat):
            check()
            if 'x' in cache and np.array_equal(flat,cache['x']):return cache['r'],cache['jac']
            q=flat.reshape(n,7)
            p,r,jp,ja=optimizer_fk_batch(model,B@q,backend,check,**({"full_orientation":True} if adaptive else {}))
            if adaptive:
                full_ja=ja.reshape(m,3,3,7)
                ja=full_ja[:,:,2,:]
            axis=r[:,:,2]
            # Exact surface aim objective, including between-node samples.
            error=p+d[:,None]*axis-h
            aim_gain=weight/2e-5
            # On cubic refinement retain a stronger source-knot objective:
            # a smaller mid-edge residual cannot trade away a source hit.
            point_gain=np.full(m,aim_gain)
            if adaptive:point_gain[source_idx]*=12.
            elif trial:point_gain[source_idx]*=6.
            aim=error*point_gain[:,None]
            j_aim=(jp+d[:,None,None]*ja)*point_gain[:,None,None]
            tilt=orig_axis[:,None,:]@axis[:,:,None]
            tilt=tilt[:,0,0]-cos_limit
            cone=np.minimum(tilt,0.)*10000.
            j_cone=np.einsum('ni,nij->nj',orig_axis,ja)*(tilt<0)[:,None]*10000.
            geom=np.column_stack((aim,cone)).ravel()
            geom_j=block_diag(list(np.concatenate((j_aim,j_cone[:,None,:]),axis=1)),format='csr')@T
            p0,jp0=p[source_idx],jp[source_idx]
            if adaptive and cubic is not None:
                dt=np.diff(clock)
                i=np.arange(n-1)
                D=csr_matrix((np.r_[-1./dt,1./dt],(np.tile(i,2),np.r_[i,i+1])),shape=(n-1,n))
                half=.5*(dt[:-1]+dt[1:])
                i=np.arange(n-2)
                E=csr_matrix((np.r_[-1./half,1./half],(np.tile(i,2),np.r_[i,i+1])),shape=(n-2,n-1))
                vv=D@q;aa=E@vv
                Jv=kron(D,eye(7),format='csr');Ja=kron(E@D,eye(7),format='csr')
            else:
                vv,aa,Jv,Ja=chord_dynamics(q,p0,jp0,speed)
            # Retain a smooth low-demand branch with headroom for the exact
            # spline and ramps. Saturation is never permitted by the validator.
            vn=vv/v; an=aa/a
            # Feasibility restoration: unlike the original headroom-biased
            # objective, only penalize approaching the true limit heavily.
            # The independent exact polynomial checks are not relaxed.
            threshold=.70 if task_space or adaptive else .35
            def penalty(z,soft,gain):
                return soft*z+gain*np.sign(z)*np.maximum(np.abs(z)-threshold,0.)
            def grad(z,soft,gain,limit):
                return ((soft+gain*(np.abs(z)>threshold))/limit).ravel()[:,None]
            Jv=Jv.multiply(grad(vn,.15,20.,v))
            Ja=Ja.multiply(grad(an,.5,120.,a))
            # Prefer the already approved direction and seed, without fixing
            # roll or over-constraining redundant DOF. Hard gates follow.
            orient=(axis[source_idx]-ref_axis)*.5
            orient_j=block_diag(list(ja[source_idx]*.5),format='csr')
            # Do not intentionally inflate TCP length just to lower acceleration.
            e=np.diff(p0,axis=0)
            ln=np.linalg.norm(e,axis=1)
            direction=e/ln[:,None]
            gl=np.zeros((n,7))
            gl[:-1]-=np.einsum('ni,nij->nj',direction,jp0[:-1])
            gl[1:]+=np.einsum('ni,nij->nj',direction,jp0[1:])
            length_err=(ln.sum()-ref_len)*100.
            rr=np.r_[geom,penalty(vn,.15,20.).ravel(),penalty(an,.5,120.).ravel(),
                     orient.ravel(),length_err,.02*(flat-seed.ravel())]
            jac=vstack((geom_j,Jv,Ja,orient_j,csr_matrix(gl.ravel()[None,:]*100.),reg),format='csr')
            if task_space and guide_target is not None:
                # Keep the new Cartesian allocation present while fitting
                # redundant joints, rather than immediately collapsing back
                # to the original sharp polyline.
                g=1500. if trial==0 else 500.
                rr=np.r_[rr,((p0-guide_target)*g).ravel()]
                jac=vstack((jac,block_diag(list(jp0*g),format='csr')),format='csr')
            if curvature:
                # Redistribute geometric TCP arc length, not painting speed.
                # Every original hit stays in the optimization and the sum
                # is constrained separately to retain the original slot.
                k=(16000. if trial==0 else 10000.) if task_space else (12000. if trial==0 else 6000.)
                edge_rows=np.repeat(np.arange(n-1),7)
                col_l=np.arange((n-1)*7)
                jl=-np.einsum('ni,nij->nj',direction,jp0[:-1])
                jr=np.einsum('ni,nij->nj',direction,jp0[1:])
                lj=csr_matrix((np.r_[jl.ravel(),jr.ravel()],
                               (np.r_[edge_rows,edge_rows],np.r_[col_l,col_l+7])),shape=(n-1,n*7))
                rr=np.r_[rr,k*(ln-desired),8000.*(ln.sum()-ref_len)]
                jac=vstack((jac,lj*k,csr_matrix(gl.ravel()[None,:]*8000.)),format='csr')
                if spline_acc is not None:
                    ac=(spline_acc@flat).reshape(-1,7)/a
                    rr=np.r_[rr,penalty(ac,.2,60.).ravel()]
                    jac=vstack((jac,spline_acc.multiply(grad(ac,.2,60.,a))),format='csr')
            if adaptive and spline_acc is not None:
                ac=(spline_acc@flat).reshape(-1,7)/a
                rr=np.r_[rr,penalty(ac,.25,150.).ravel()]
                jac=vstack((jac,spline_acc.multiply(grad(ac,.25,150.,a))),format='csr')
            if cubic is not None:
                basis,idx=cubic
                cp,cr,cjp,cja=optimizer_fk_batch(model,basis@q,backend,check,**({"full_orientation":True} if adaptive else {}))
                if adaptive:
                    full_cja=cja.reshape(len(idx),3,3,7)
                    cja=full_cja[:,:,2,:]
                caxis=cr[:,:,2]
                p_a,p_b=p0[idx],p0[idx+1]
                chord=p_b-p_a; delta=cp-p_a
                norm2=np.sum(chord*chord,axis=1)
                if np.min(norm2)<1e-16:raise PlanRejected("Degenerate cubic surface edge")
                raw=np.sum(delta*chord,axis=1)/norm2
                alpha=np.clip(raw,0.,1.)
                dd=dist[idx+1]-dist[idx]
                hh=hits[idx+1]-hits[idx]
                d_mid=dist[idx]+dd*alpha
                # Same TCP projection fraction as the actual surface validator.
                er=cp+d_mid[:,None]*caxis-hits[idx]-alpha[:,None]*hh
                phase=(raw>0.)&(raw<1.)
                dc=chord/norm2[:,None]*phase[:,None]
                da=(-(chord+delta)+2*alpha[:,None]*chord)/norm2[:,None]*phase[:,None]
                db=(delta-2*alpha[:,None]*chord)/norm2[:,None]*phase[:,None]
                f_alpha=caxis*dd[:,None]-hh
                cp_j=cjp+d_mid[:,None,None]*cja+f_alpha[:,:,None]*np.einsum('ni,nij->nj',dc,cjp)[:,None,:]
                ca_j=f_alpha[:,:,None]*np.einsum('ni,nij->nj',da,jp0[idx])[:,None,:]
                cb_j=f_alpha[:,:,None]*np.einsum('ni,nij->nj',db,jp0[idx+1])[:,None,:]
                count=len(idx); row=np.arange(count)
                La=csr_matrix((np.ones(count),(row,idx)),shape=(count,n))
                Lb=csr_matrix((np.ones(count),(row,idx+1)),shape=(count,n))
                cj=(block_diag(list(cp_j),format='csr')@kron(basis,eye(7),format='csr')
                   +block_diag(list(ca_j),format='csr')@kron(La,eye(7),format='csr')
                   +block_diag(list(cb_j),format='csr')@kron(Lb,eye(7),format='csr'))
                # Only this is a soft shaping target, not an acceptance
                # tolerance. The existing 0.1 mm surface gate stays exact.
                cgain=aim_gain*(2.5 if adaptive else 1.5 if curvature else .7)
                rr=np.r_[rr,(er*cgain).ravel()]
                jac=vstack((jac,cj*cgain),format='csr')
                if adaptive:
                    # Fit the full selected orientation corridor, not merely
                    # the spray-axis aim at each cubic witness. This preserves
                    # the existing 0.5-degree full-frame gate. Endpoint
                    # sensitivity uses a local linearization; only independent
                    # full-frame Slerp certification may accept the proposal.
                    r0=r[source_idx]
                    ra,rb=r0[idx],r0[idx+1]
                    rv=Rotation.from_matrix(np.swapaxes(ra,1,2)@rb).as_rotvec()
                    expected=ra@Rotation.from_rotvec(alpha[:,None]*rv).as_matrix()
                    er_rot=(cr-expected).reshape(count,9)
                    cross=np.zeros((count,3,3))
                    cross[:,0,1]=-rv[:,2];cross[:,0,2]=rv[:,1]
                    cross[:,1,0]=rv[:,2];cross[:,1,2]=-rv[:,0]
                    cross[:,2,0]=-rv[:,1];cross[:,2,1]=rv[:,0]
                    d_alpha=-(expected@cross).reshape(count,9)
                    full0=full_ja[source_idx].reshape(n,9,7)
                    rc=full_cja.reshape(count,9,7)+d_alpha[:,:,None]*np.einsum('ni,nij->nj',dc,cjp)[:,None,:]
                    ra_j=-(1.-alpha)[:,None,None]*full0[idx]+d_alpha[:,:,None]*np.einsum('ni,nij->nj',da,jp0[idx])[:,None,:]
                    rb_j=-alpha[:,None,None]*full0[idx+1]+d_alpha[:,:,None]*np.einsum('ni,nij->nj',db,jp0[idx+1])[:,None,:]
                    rj=(block_diag(list(rc),format='csr')@kron(basis,eye(7),format='csr')
                        +block_diag(list(ra_j),format='csr')@kron(La,eye(7),format='csr')
                        +block_diag(list(rb_j),format='csr')@kron(Lb,eye(7),format='csr'))
                    rg=250.*weight
                    rr=np.r_[rr,(er_rot*rg).ravel()]
                    jac=vstack((jac,rj*rg),format='csr')
            cache.update(x=flat.copy(),r=rr,jac=jac)
            return rr,jac
        try:
            fit=least_squares(lambda z:evaluate(z)[0],x,jac=lambda z:evaluate(z)[1],
                bounds=(lo,hi),max_nfev=100 if curvature else 60,ftol=1e-6,gtol=1e-6,xtol=1e-7,x_scale='jac')
            x=fit.x
        except TimeoutError:
            x=cache.get('x',x)
        except (PlanRejected,ValueError,np.linalg.LinAlgError) as exc:
            log(f"Sparse surface trial {trial+1}: {exc}")
            continue
        q=x.reshape(n,7).copy()
        corrected=[]
        for i,(t,value) in enumerate(zip(targets,q)):
            stop()
            valid=valid_replacement(model,value,dist[i],hits[i],rotation[i].as_matrix(),
                                    constraints[t.row_index],tilt_deg)
            if valid is None or abs(axial_roll_deg(rotation[i].as_matrix(),valid[1]))>roll_limit+1e-6:
                log(f"Sparse surface trial {trial+1}: original source constraint at row {t.row_index} rejected")
                break
            p,r,*_=valid
            corrected.append([*p,*Rotation.from_matrix(r).as_quat()])
        if len(corrected)!=n:continue
        if any(np.max(np.abs(q-old))<1e-6 for old in seen):continue
        seen.append(q.copy())
        log(f"Sparse surface trial {trial+1}: {n}/{n} source constraints met at requested "
            f"{speed*1000:.3f} mm/s; pending exact geometry and dynamic validation")
        if adaptive and clock_out is not None and cubic is not None:
            clock_out["clock"]=clock.copy()
        yield q,np.asarray(corrected),dist.copy()
