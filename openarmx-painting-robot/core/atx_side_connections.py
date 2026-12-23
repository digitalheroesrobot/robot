"""Coverage-first CAD-checked vertical links across all faces of one side group."""
import numpy as np

from core.atx_side_surface import vertical_guide_ok


def connected_tracks(poses, reachable, passed, lo, hi, rotation, search, stop, *, limit=12, max_paths=2048):
    """Build bounded alternatives from reachable anchors, independent of guide IDs.

    Every new spray-on link is checked with the existing full CAD witness and
    interpolation validator. Unknown sampled stations never establish a slot.
    """
    from core.atx_anchor_recovery import exact_anchor
    ids=[i for i,p in enumerate(poses) if p["pose_id"] in reachable]
    if len(ids)<2:return [],{},False
    masks={i:np.array([i in passed.get(j,()) and i in passed.get(j+1,())
                       for j in range(lo,hi)],bool) for i in ids}
    ids=[i for i in ids if masks[i].any()]
    if len(ids)<2:return [],{},False
    xyz=np.asarray([poses[i]["nozzle_mm"] for i in ids],float)@rotation.T
    anchors={};links={};outgoing={i:[] for i in ids}
    limited=False
    for k,i in enumerate(ids):
        stop()
        delta=xyz-xyz[k]
        candidates=np.flatnonzero((delta[:,2]>1e-7)&
            (np.linalg.norm(delta[:,:2],axis=1)<=np.tan(np.deg2rad(30.))*delta[:,2]+1e-8))
        # Include alternative faces and guide IDs, not just the nearest
        # original guide. Prefer nearby candidates with shared checked time.
        candidates=sorted((j for j in candidates if (masks[i]&masks[ids[j]]).any()),
                          key=lambda j:(float(np.linalg.norm(delta[j])),ids[j]))
        limited=limited or len(candidates)>limit
        candidates=candidates[:limit]
        for j in candidates:
            stop();b=ids[j]
            for a in (i,b):
                if a not in anchors:anchors[a]=exact_anchor(poses[a],search)
            if anchors[i] is None or anchors[b] is None:continue
            bridge=search.connect(anchors[i],anchors[b])
            if bridge is None:continue
            points=[anchors[i],*bridge,anchors[b]]
            if not vertical_guide_ok(np.asarray([p["nozzle_mm"] for p in points])@rotation.T):continue
            links[i,b]=points
            outgoing[i].append(b)
    # Build longer alternatives with a shared positive sampled interval. A
    # separate route is generated for each distinct availability pattern.
    stations={tuple(i for i in ids if masks[i][k]) for k in range(hi-lo)}
    paths=set()
    for available in sorted(stations):
        stop()
        allowed=set(available)
        # DAG longest chain, plus all valid two-anchor links as alternatives.
        best={}
        for i in sorted(allowed,key=lambda i:float(np.asarray(poses[i]["nozzle_mm"])@rotation[2]),reverse=True):
            choices=[(i,*best[b]) for b in outgoing[i] if b in best]
            best[i]=max(choices,key=lambda p:(len(p),tuple(-j for j in p))) if choices else (i,)
            if len(best[i])>1:paths.add(best[i])
        # Individual links remain recoverable if a longer chain doesn't fit.
    paths.update(links)
    ordered=sorted(paths,key=lambda p:(-len(p),p))
    limited=limited or len(ordered)>max_paths
    return ordered[:max_paths],links,limited


def make_connected_stroke(path,links):
    points=[];indices=[]
    for a,b in zip(path,path[1:]):
        edge=links[a,b]
        if not points:indices.append(0);points.extend(edge)
        else:points.extend(edge[1:])
        indices.append(len(points)-1)
    return points,indices
