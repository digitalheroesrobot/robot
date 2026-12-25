"""Side-only continuous serpentine proposals; CAD and sampled-X checks.

No new IK is claimed for a curve. Stationary AT2 and moving AT4 certify the
complete merged path, including every connector, with their unchanged limits.
"""
import math
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def part_points(part, guides, by_id):
    """Copy the EXACT dense guide and sparse anchor identities in travel order."""
    if "connected_points" in part:
        return [dict(p) for p in part["connected_points"]]
    raw=guides[part["standard_stroke_index"]]
    ids=part["pose_ids"]
    match={by_id[i]["standard_point_index"]:i for i in ids}
    points=[]
    for j in range(min(match),max(match)+1):
        p=raw["points"][j]
        q=dict(nozzle_mm=np.asarray(p["nozzle"]).tolist(),surface_mm=np.asarray(p["surface"]).tolist(),
            quat_xyzw=np.asarray(p["quat"]).tolist(),face=int(p["face"]),
            surface_normal=np.asarray(p.get("surface_normal",p["normal"])).tolist(),
            surface_id=int(p.get("patch_id",raw["patch_id"])))
        if j in match:
            anchor=by_id[match[j]]
            # The saved pose is the authoritative anchor, including quaternion sign.
            if (not np.allclose(q["nozzle_mm"],anchor["nozzle_mm"],atol=1e-6,rtol=0)
                    or not np.allclose(q["surface_mm"],anchor["surface_mm"],atol=1e-6,rtol=0)
                    or q["face"]!=anchor["face"] or q["surface_id"]!=anchor["surface_id"]
                    or abs(np.dot(q["quat_xyzw"],anchor["quat_xyzw"]))<1-1e-9):
                return None
            q.update(nozzle_mm=list(anchor["nozzle_mm"]),surface_mm=list(anchor["surface_mm"]),
                     quat_xyzw=list(anchor["quat_xyzw"]),atx_pose_ids=[match[j]])
        points.append(q)
    if part["reverse"]:points.reverse()
    return points


def _xyz(p):
    return np.asarray(p["nozzle_mm"],float)


def _arc(points):
    return np.r_[0.,np.cumsum(np.linalg.norm(np.diff([_xyz(p) for p in points],axis=0),axis=1))]


def check_points(points, search, stop):
    """Match Finish Spray Path's CAD admission; don't choose an unusable route."""
    from core.atx_anchor_recovery import exact_anchor
    if not points or len(points)<2 or len(points)>30000:return False
    for p in points:
        stop()
        w=search.witness(p["nozzle_mm"],p["quat_xyzw"])
        if w is None or np.linalg.norm(np.asarray(w["surface_mm"])-p["surface_mm"])>1e-4:return False
        if p.get("atx_pose_ids") and any(exact_anchor(dict(p,pose_id=i),search) is None for i in p["atx_pose_ids"]):
            return False
    return all(search.segment(a,b) is not None for a,b in zip(points,points[1:]))


def rounded_connector(left,right,search,stop):
    """Tangent-matched cubic transition; preserve every original waypoint.

    The cubic is a proposal only. Check each emitted point and EVERY chord
    with the same CAD gun clearance, ray, standoff and tilt witness as ATX.
    If the original endpoints cannot be connected smoothly, return None.
    """
    a,b=left[-1],right[0]
    p,q=_xyz(a),_xyz(b)
    va=p-_xyz(left[-2]);vb=_xyz(right[1])-q
    na,nb=np.linalg.norm(va),np.linalg.norm(vb)
    if min(na,nb)<1e-8:return None
    va/=na;vb/=nb
    chord=float(np.linalg.norm(q-p))
    if chord<1e-8:
        # Exact coincident anchor can be shared, not a zero-length cusp.
        if va@vb<math.cos(math.radians(15.)) or abs(np.dot(a["quat_xyzw"],b["quat_xyzw"]))<1-1e-9:return None
        if np.linalg.norm(np.asarray(a["surface_mm"])-b["surface_mm"])>1e-6:return None
        return []
    rotations=Rotation.from_quat([a["quat_xyzw"],b["quat_xyzw"]])
    angle=float((rotations[0].inv()*rotations[1]).magnitude())
    interp=Slerp([0.,1.],rotations)
    for fraction in (.50,.33,.20,.75):
        stop()
        c=p+va*chord*fraction; d=q-vb*chord*fraction
        polygon=float(np.linalg.norm(c-p)+np.linalg.norm(d-c)+np.linalg.norm(q-d))
        n=max(8,math.ceil(1.5*polygon/min(5.,search.spacing)),math.ceil(math.degrees(angle)/5.))
        if n>4000:continue
        t=np.linspace(0.,1.,n+1)
        u=1.-t
        xyz=u[:,None]**3*p+3*(u*u*t)[:,None]*c+3*(u*t*t)[:,None]*d+t[:,None]**3*q
        steps=np.diff(xyz,axis=0)
        lens=np.linalg.norm(steps,axis=1)
        if np.any(lens<1e-6):continue
        tangents=np.vstack((va,steps/lens[:,None],vb))
        # Reject near cusps even on paintable CAD. AT2 still checks actual dynamics.
        if np.any(np.sum(tangents[:-1]*tangents[1:],axis=1)<math.cos(math.radians(30.))):continue
        points=[];previous=a
        for pos,quat in zip(xyz[1:-1],interp(t[1:-1]).as_quat()):
            stop()
            w=search.witness(pos,quat)
            if w is None or search.segment(previous,w) is None:break
            points.append(w);previous=w
        else:
            if search.segment(previous,b) is not None:return points
    # Curved straight-line interpolation can fail at a CAD corner even
    # when a paintable surface detour exists. Smooth that CAD path rather
    # than inserting a spray-off transfer or an unchecked free-air chord.
    if not hasattr(search,"connect"):return None
    guide=search.connect(a,b)
    if guide is None:return None
    return smooth_detour(a,b,va,vb,guide,search,stop)


def smooth_detour(a,b,va,vb,guide,search,stop):
    """Tangent-continuous interpolation of a checked surface detour."""
    from scipy.interpolate import CubicHermiteSpline
    controls=[a,*guide,b]
    xyz=np.asarray([p["nozzle_mm"] for p in controls],float)
    chord=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    if np.any(chord<1e-8) or len(controls)>4000:return None
    arc=np.r_[0.,np.cumsum(chord)]
    rotations=Rotation.from_quat([p["quat_xyzw"] for p in controls])
    interp=Slerp(arc,rotations)
    tangent=np.empty_like(xyz);tangent[0]=va;tangent[-1]=vb
    if len(xyz)>2:
        tangent[1:-1]=(xyz[2:]-xyz[:-2])/(arc[2:]-arc[:-2])[:,None]
    for scale in (1.,.7,.4):
        stop()
        spline=CubicHermiteSpline(arc,xyz,tangent*scale,axis=0)
        divisions=[max(4,math.ceil(2*d/min(5.,search.spacing)),
                       math.ceil(math.degrees((r.inv()*q).magnitude())/5.))
                   for d,r,q in zip(chord,rotations[:-1],rotations[1:])]
        if sum(divisions)>4000:continue
        t=np.r_[np.concatenate([np.linspace(l,r,n+1)[:-1] for l,r,n in zip(arc,arc[1:],divisions)]),arc[-1]]
        pos=spline(t);delta=np.diff(pos,axis=0);lens=np.linalg.norm(delta,axis=1)
        if np.min(lens)<1e-6:continue
        directions=np.vstack((va,delta/lens[:,None],vb))
        if np.any(np.sum(directions[:-1]*directions[1:],axis=1)<math.cos(math.radians(30.))):continue
        out=[];previous=a
        for x,q in zip(pos[1:-1],interp(t[1:-1]).as_quat()):
            stop()
            w=search.witness(x,q)
            if w is None or search.segment(previous,w) is None:break
            out.append(w);previous=w
        else:
            if search.segment(previous,b) is not None:return out
    return None


def join_pair(left,right,bridge):
    if not bridge and np.linalg.norm(_xyz(left[-1])-_xyz(right[0]))<1e-8:
        a,b=left[-1],right[0]
        # One row can only carry one CAD witness. Never silently discard a
        # different anchor's face or pose; leave that connection disconnected.
        if (a["face"]!=b["face"] or a["surface_id"]!=b["surface_id"]
                or not np.allclose(a["quat_xyzw"],b["quat_xyzw"],atol=1e-6,rtol=0)):
            return None,None
        p=dict(a,atx_pose_ids=list(dict.fromkeys(a.get("atx_pose_ids",[])+b.get("atx_pose_ids",[]))))
        return left[:-1]+[p]+right[1:],len(left)-1
    return left+bridge+right,len(left)+len(bridge)


def checked_chain_timing(points,spans,start,upper,conveyor,maximum):
    """Maximize duration at constant cruise, respecting every original X bracket.

    A merged stroke need not share one bracket: each original vertical span
    must be inside its own consecutive passed range at its scheduled time.
    """
    arc=_arc(points)
    length=float(arc[-1])
    if length<=1e-8 or np.any(np.diff(arc)<=1e-8) or upper<=start:return None
    low=1./maximum
    high=(upper-start)/(conveyor*length)
    for span in spans:
        i,j=span["indices"]
        lo,hi=span["bracket_x_m"]
        if arc[i]<=1e-8:
            if start<lo-1e-9:return None
        else:low=max(low,(lo-start)/(conveyor*arc[i]))
        high=min(high,(hi-start)/(conveyor*arc[j]))
    if high<low-1e-12 or high<=0:return None
    speed=1./high
    if speed>maximum+1e-7:return None
    end=start+conveyor*length/speed
    return dict(length_mm=length,start_x_m=start,end_x_m=end,
                speed_mm_s=speed,window_s=(end-start)/conveyor,painting_time_s=length/speed)


def verify_chain(part,points,conveyor):
    """Recheck materialized geometry and the exact ordered subpath timing."""
    spans=part.get("continuous_subpaths")
    windows=part.get("continuous_anchor_windows")
    if not spans and not windows:
        if part.get("endpoint_first"):raise ValueError("Incomplete continuous side anchor timing")
        return
    arc=_arc(points)
    if len(points)<2 or np.any(np.diff(arc)<=1e-8):raise ValueError("Degenerate continuous side route")
    if windows:
        required={(i,k) for i,p in enumerate(points) for k in p.get("atx_pose_ids",[])}
        seen=set()
        for w in windows:
            i,k=w["index"],w["pose_id"]
            lo,hi=w["bracket_x_m"]
            if (i,k) not in required or (i,k) in seen:
                raise ValueError("Invalid continuous side anchor window")
            x=part["start_x_m"]+conveyor*arc[i]/part["speed_mm_s"]
            if w.get("arrival_deferred") is True:
                # The old ATX bracket is evidence only for the original pose.
                # A changed pose must be independently solved at AT2 and AT4,
                # never labelled as an ATX passing sample.
                refs=part.get("fixed_baseline_source_points",[])
                if (not part.get("endpoint_first") or not part.get("fixed_baseline")
                        or len(refs)!=len(points) or refs[i].get("connector_only")
                        or k not in refs[i].get("atx_pose_ids",[])
                        or np.linalg.norm(_xyz(refs[i])-_xyz(points[i]))<=1e-6
                        or not np.isfinite([lo,hi]).all() or lo>hi
                        or lo<part["start_x_m"]-1e-9 or hi>part["end_x_m"]+1e-9
                        or part.get("stationary_start_checked") is not False):
                    raise ValueError("Invalid deferred side anchor arrival")
            elif not lo-1e-9<=x<=hi+1e-9:
                raise ValueError("Continuous side anchor moved outside its checked arrival window")
            seen.add((i,k))
        if seen!=required:raise ValueError("Incomplete continuous side anchor timing")
    if not spans:return
    previous=-1
    for span in spans:
        i,j=span["indices"];lo,hi=span["bracket_x_m"]
        if not (0<=i<j<len(points) and i>=previous):raise ValueError("Invalid continuous side span")
        start=part["start_x_m"]+conveyor*arc[i]/part["speed_mm_s"]
        end=part["start_x_m"]+conveyor*arc[j]/part["speed_mm_s"]
        if not lo-1e-9<=start<end<=hi+1e-9:raise ValueError("Continuous side subpath moved outside its checked X bracket")
        previous=j
    if spans[0]["indices"][0]!=0 or previous!=len(points)-1:raise ValueError("Incomplete continuous side route")


def connect_side_runs(parts,guides,by_id,grid,passed,pose_index,search,conveyor,maximum,stop,*,occupied=None):
    """Bounded partition of the chronological stroke list into smooth runs.

    Reuse existing allocated slots, spending former inter-stroke gaps on
    actual connector geometry. Optimize fewest partitions, then peak speed,
    then paint time. Never drop an original selected stroke or waypoint.
    """
    if len(parts)<2:return parts
    grid=np.asarray(grid,float)
    points=[part_points(p,guides,by_id) for p in parts]
    links={};valid={}
    def checked(i):
        if i not in valid:valid[i]=check_points(points[i],search,stop)
        return valid[i]
    def stationary(start,ids):
        k=int(np.searchsorted(grid,start))
        if k<len(grid) and abs(grid[k]-start)<1e-9:stations=[k]
        elif k>0 and abs(grid[k-1]-start)<1e-9:stations=[k-1]
        elif 0<k<len(grid):stations=[k-1,k]
        else:return False
        required={pose_index[i] for i in ids}
        return all(required<=passed.get(k,set()) for k in stations)
    # Dynamic programming over adjacent original strokes, with singletons as
    # guaranteed fallbacks. Bounded run length limits geometry work.
    n=len(parts);best=[None]*(n+1);best[0]=[]
    def quality(route):
        return (len(route),max(p["speed_mm_s"] for p in route),-sum(p["painting_time_s"] for p in route))
    for i in range(n):
        stop()
        if best[i] is None:continue
        def offer(j,part):
            proposal=best[i]+[part]
            if best[j] is None or quality(proposal)<quality(best[j]):best[j]=proposal
        offer(i+1,parts[i])
        if not checked(i):continue
        chain=points[i]
        spans=[dict(indices=[0,len(chain)-1],bracket_x_m=list(parts[i]["checked_bracket_x_m"]))]
        for j in range(i+1,min(n,i+32)):
            stop()
            ids=[k for p in parts[i:j+1] for k in p["pose_ids"]]
            start=parts[i]["start_x_m"]
            if not stationary(start,ids) or not checked(j):break
            if j-1 not in links:links[j-1]=rounded_connector(points[j-1],points[j],search,stop)
            bridge=links[j-1]
            if bridge is None:break
            merged,offset=join_pair(chain,points[j],bridge)
            if merged is None or len(merged)>30000:break
            chain=merged
            spans=spans+[dict(indices=[offset,len(chain)-1],bracket_x_m=list(parts[j]["checked_bracket_x_m"]))]
            upper=parts[j]["end_x_m"]
            timing=checked_chain_timing(chain,spans,start,upper,conveyor,maximum)
            if timing is None:continue
            if occupied is not None and np.any(occupied & (
                    (grid[:-1]<timing["end_x_m"]-1e-10) &
                    (grid[1:]>timing["start_x_m"]+1e-10))):continue
            anchors=[k for p in chain for k in p.get("atx_pose_ids",[])]
            if set(anchors)!=set(ids):continue
            candidate=dict(parts[i],**timing)
            candidate.update(pose_ids=anchors,connected_points=chain,standard_stroke_index=-1,
                reverse=False,checked_bracket_x_m=[start,upper],continuous_subpaths=spans,
                connected_stroke_count=j-i+1,reserved_until_x_m=parts[j]["reserved_until_x_m"])
            candidate.pop("joint_timing_weight",None)
            verify_chain(candidate,chain,conveyor)
            offer(j+1,candidate)
    return best[n] if best[n] is not None else parts
