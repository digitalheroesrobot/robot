"""Surface-preserving GPU pose hypotheses, no ROS or motion commands.

A numerical hypothesis is never a certificate. The ROS-side admission
recomputes original FK, surface hit, standoff, tilt, roll and all live checks.
"""
import math
import time
import numpy as np
from scipy.spatial.transform import Rotation
from CuRobo_Search import graph_paths, neighbor_seeds


def pose_grid(hit,orientation,lo,hi,tilt_limit,rolls,stage):
    """Exact hit point/allowed gap; swing first, then axial roll."""
    if (not np.isfinite(np.r_[hit,orientation.ravel(),lo,hi,tilt_limit]).all()
            or not .05-1e-10<=lo<=hi or not 0<=tilt_limit<=45):
        raise ValueError("Invalid approved surface bounds")
    if not rolls:raise ValueError("No permitted tool roll")
    rolls=list(dict.fromkeys(float(a) for a in rolls))
    # Coarse low-cost grid first; refine intermediate tilt and azimuth later.
    if stage==0:
        selected=[a for a in rolls if abs(a)%45.<1e-7][:8] or rolls[:1]
        if len(selected)<3:selected=rolls[:8]
        fractions=(0.,.5,1.);azimuth=np.arange(8)*45.
    else:
        selected=rolls;fractions=(.25,.75,1.);azimuth=np.arange(8)*45.+22.5
    distances=[hi] if hi-lo<1e-9 else ([hi,lo] if stage==0 else [(hi+lo)/2.,hi,lo])
    swing=[]
    for f in fractions:
        tilt=f*tilt_limit
        for az in ([0.] if tilt<1e-8 else azimuth):
            a=math.radians(az)
            swing.append((tilt,Rotation.from_rotvec(math.radians(tilt)*np.array([math.cos(a),math.sin(a),0.])).as_matrix()))
    # Deduplicate zero tilt if the approved range is zero.
    if tilt_limit==0:swing=swing[:1]
    roll_m=Rotation.from_euler("z",np.asarray(selected)[:,None],degrees=True).as_matrix()
    result=[]
    for tilt,m in swing:
        rot=orientation@m@roll_m
        for d in distances:
            pos=hit-d*rot[:,:,2]
            result.extend((p,r,float(d),float(a),float(tilt)) for p,r,a in zip(pos,rot,selected))
    return result


def prune_layer(layer,seed,limit=72):
    """Keep diverse joint branches, biased toward small surface corrections."""
    if not layer:return []
    # Deduplicate rounded joint configurations without altering them.
    ordered=sorted(layer,key=lambda c:c[3]+.02*np.linalg.norm(c[0]-seed)**2)
    kept=[];seen=set()
    for c in ordered:
        q=c[0]
        key=tuple(np.round(q,3))
        if key in seen:continue
        seen.add(key);kept.append(c)
        if len(kept)>=limit:break
    return kept


def connect_layers(layers,start,max_paths=6):
    n=len(layers);k=max(1,max(map(len,layers)))
    q=np.zeros((n,k,7));ok=np.zeros((n,k),bool);roll=np.zeros((n,k));pen=np.zeros((n,k))
    for i,layer in enumerate(layers):
        for j,(v,d,a,cost) in enumerate(layer):
            q[i,j]=v;ok[i,j]=True;roll[i,j]=a;pen[i,j]=cost
    paths,report=graph_paths(q,ok,roll,start,node_penalty=pen,max_paths=max_paths,return_indices=True)
    proposals=[dict(joints=v.tolist(),distances=[float(layers[i][j][1]) for i,j in enumerate(indices)],
                    cost=cost,method="CUROBO_SURFACE_GRAPH") for v,_,cost,indices in paths]
    return proposals,report,q,ok


def search_surface(engine,job):
    """Batched cuRobo IK over surface-preserving targets, with targeted gap repair.

    Cache one coarse layer set per exact request, never cache certificates or
    bypass scene validation. Fixed anchor rows cannot be altered.
    """
    began=time.perf_counter()
    p=np.asarray(job["positions"],float);r=np.asarray(job["orientations"],float)
    hits=np.asarray(job["hits"],float);bounds=np.asarray(job["bounds"],float)
    start=np.asarray(job["start"],float);tilt=float(job["tilt_deg"]);rolls=job["rolls"]
    n=len(p);stage=int(job["stage"]);anchors=job.get("anchors",{})
    if (not 2<=n<=2000 or p.shape!=(n,3) or hits.shape!=(n,3) or r.shape!=(n,3,3)
            or bounds.shape!=(n,2) or start.shape!=(7,) or stage not in (0,1)
            or not np.isfinite(np.r_[p.ravel(),r.ravel(),hits.ravel(),bounds.ravel(),start]).all()):
        raise ValueError("Invalid surface search context")
    key=(p.tobytes(),r.tobytes(),hits.tobytes(),bounds.tobytes(),start.tobytes(),tilt,tuple(rolls),repr(anchors))
    cache=getattr(engine,"_surface_layers",None)
    if stage==1 and cache is not None and cache[0]==key:
        layers=[list(x) for x in cache[1]]
        _,report,q,ok=connect_layers(layers,start,max_paths=1)
        seeds=neighbor_seeds(q,ok,start)
        missing=[i-1 for i in report["missing_rows"]]
        prefix=report["longest_prefix"]
        if prefix<n:missing.append(prefix)
        # Re-solve gap and nearby rows in both directions; if the graph was
        # complete but rejected by independent validation, diversify all rows.
        rows=sorted({j for i in missing for j in range(max(0,i-3),min(n,i+4))}) if missing else list(range(n))
        reverse=neighbor_seeds(q,ok,start,reverse=True)
    else:
        layers=[[] for _ in range(n)];rows=list(range(n))
        seeds=np.broadcast_to(start,(n,7)).copy();reverse=seeds.copy()
        exact=getattr(engine,"_last_roll_ladder",None)
        if exact is not None and np.array_equal(exact[0],p) and np.array_equal(exact[1],r):
            q,ok=exact[2:4]
            seeds=neighbor_seeds(q,ok,start);reverse=neighbor_seeds(q,ok,start,reverse=True)
            # Reuse exact-geometry IK solutions at recorded standoff only.
            angles=exact[4]
            for i in range(n):
                for j in np.flatnonzero(ok[i]&np.isfinite(q[i]).all(axis=1)):
                    layers[i].append((q[i,j],float(bounds[i,1]),float(angles[j]),0.))
                layers[i]=prune_layer(layers[i],seeds[i])
    fixed={}
    for k,a in anchors.items():
        i=int(k);q=np.asarray(a["joints"],float);d=float(a["distance"]);roll=float(a["roll"])
        if not 0<=i<n or q.shape!=(7,) or not np.isfinite(np.r_[q,d,roll]).all() or not bounds[i,0]-1e-10<=d<=bounds[i,1]+1e-10:
            raise ValueError("Invalid fixed neighbor anchor")
        fixed[i]=(q,d,roll,0.);layers[i]=[fixed[i]]
    # Anchor nearest branch for neighboring missing rows; fixed rows remain frozen.
    for i in rows:
        if fixed:
            closest=min(fixed,key=lambda j:abs(i-j));seeds[i]=fixed[closest][0]
            reverse[i]=seeds[i]
    rows=[i for i in rows if i not in fixed]
    # Missing IK rows get priority over already populated rows. Hard wall
    # budget is optional proposal search only; original recovery remains.
    rows.sort(key=lambda i:(bool(layers[i]),i))
    poses=0;searched=0
    for begin in range(0,len(rows),4):
        if time.perf_counter()-began>45.:break
        block=rows[begin:begin+4];items=[];owner=[]
        for i in block:
            grid=pose_grid(hits[i],r[i],*bounds[i],tilt,rolls,stage)
            items.extend(grid);owner.extend([i]*len(grid))
        if not items:continue
        qp=np.asarray([v[0] for v in items]);qr=np.asarray([v[1] for v in items])
        owner=np.asarray(owner);initial=seeds[owner].copy()
        # On refinement, seed from the opposite side for half the hypotheses.
        if stage==1:initial[1::2]=reverse[owner[1::2]]
        q,ok=engine.solve(qp,qr,seeds=8,seed=initial);poses+=len(items);searched+=len(block)
        for j,(_,_,d,roll,angle) in enumerate(items):
            i=int(owner[j]);cost=.025*(angle/45.)**2+.01*((bounds[i,1]-d)/.05)**2
            valid=ok[j]&np.isfinite(q[j]).all(axis=1)
            layers[i].extend((v,float(d),float(roll),cost) for v in q[j,valid])
        for i in block:layers[i]=prune_layer(layers[i],seeds[i])
    proposals,report,_,_=connect_layers(layers,start)
    engine._surface_layers=(key,layers)
    return dict(candidates=proposals,diagnostics=report,stage=stage,pose_hypotheses=poses,
                searched_rows=searched,seconds=time.perf_counter()-began)
