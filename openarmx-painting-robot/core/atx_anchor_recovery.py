"""Ranked ATX routes anchored in saved poses, with optional local CAD guides.

Historical IK results are planning hints only. Exterior anchors are checked
against the current complete CAD mesh; any new segment needs checked geometry
and subsequently fresh AT2 and AT4 validation.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from core.atx_group_connection import ConnectionSearch, arc
from core.atx_group_availability import group_availability
from core.standard_waypoints import generate
from core.internal_bore import detect_bore


def positive_window_ids(catalogue):
    """A single station is not an interval on a continuously moving conveyor."""
    previous={}
    eligible=set()
    poses=catalogue["poses"]
    for station in sorted(catalogue["stations"],key=lambda s:s["index"]):
        i=station["index"]
        for row in station["solutions"]:
            j=row["pose_index"]
            if previous.get(j)==i-1:eligible.add(poses[j]["pose_id"])
            previous[j]=i
    return eligible


def exact_anchor(p,search):
    """Preserve coordinates, nozzle orientation and CAD provenance, not nearest TCP."""
    face=int(p["face"])
    if not 0<=face<len(search.ok) or not search.ok[face] or search.labels[face]!=p["surface_id"]:
        return None
    value=search.witness(p["nozzle_mm"],p["quat_xyzw"])
    if value is None or np.linalg.norm(np.asarray(value["surface_mm"])-p["surface_mm"])>1e-4:
        return None
    axis=Rotation.from_quat(p["quat_xyzw"]).as_matrix()[:,2]
    if (-axis@search.normal[face]<search.cos-1e-9 or
            search.clearance.too_close(np.asarray(p["nozzle_mm"]),p["surface_id"],search.minimum)):
        return None
    return dict(nozzle_mm=list(p["nozzle_mm"]),surface_mm=list(p["surface_mm"]),
                quat_xyzw=list(p["quat_xyzw"]),face=face,surface_id=int(p["surface_id"]),
                surface_normal=(-axis).tolist(),atx_pose_ids=[p["pose_id"]])


def _match(p,anchor):
    return (np.linalg.norm(np.asarray(p["nozzle_mm"])-anchor["nozzle_mm"])<=1e-4 and
            np.linalg.norm(np.asarray(p["surface_mm"])-anchor["surface_mm"])<=1e-4 and
            np.linalg.norm(Rotation.from_quat(p["quat_xyzw"]).as_matrix()[:,2]-
                           Rotation.from_quat(anchor["quat_xyzw"]).as_matrix()[:,2])<=1e-5)


def _local_guides(raw, anchors, patch, search, internal, stop):
    """Use regenerated CAD paths as optional topology guides, never as anchors.

    For exterior routes replace matching points with exact saved controls.
    If a local guide is incomplete, only the checked connected runs survive;
    unmatched controls are recovered separately. Internal geometry is admitted
    whole only, retaining the original bore entry/withdrawal checks.
    """
    paths=[]
    if not anchors:return paths
    tree=cKDTree([p["nozzle_mm"] for p in anchors])
    for stroke in raw:
        stop()
        if stroke.get("pattern","").startswith("internal_")!=internal:continue
        points=[]
        for p in stroke["points"]:
            stop()
            if p["face"]<0:continue
            point=dict(nozzle_mm=np.asarray(p["nozzle"]).tolist(),
                surface_mm=np.asarray(p["surface"]).tolist(),quat_xyzw=np.asarray(p["quat"]).tolist(),
                face=int(p["face"]),surface_id=patch,
                surface_normal=np.asarray(p.get("surface_normal",p["normal"])).tolist())
            # Prefer exact saved pose rather than nearest regenerated position.
            matches=[anchors[i] for i in tree.query_ball_point(point["nozzle_mm"],1e-4)
                     if _match(point,anchors[i])]
            if matches:
                if internal:
                    # Preserve generated bore roll/entry witness; only exact
                    # orientation matches count as historical anchors.
                    matches=[a for a in matches if abs(np.dot(a["quat_xyzw"],point["quat_xyzw"]))>=1-1e-9]
                else:
                    point=dict(matches[0])
                if matches:point["atx_pose_ids"]=sorted({i for a in matches for i in a["atx_pose_ids"]})
            if points and np.linalg.norm(np.asarray(point["nozzle_mm"])-points[-1]["nozzle_mm"])<1e-8:
                if abs(np.dot(point["quat_xyzw"],points[-1]["quat_xyzw"]))>=1-1e-9:
                    points[-1]["atx_pose_ids"]=sorted(set(points[-1].get("atx_pose_ids",[])+point.get("atx_pose_ids",[])))
                    continue
            points.append(point)
        # Keep only full checked bore strokes (no partial insertion guesses).
        if internal:
            if len(points)>1 and any(p.get("atx_pose_ids") for p in points):paths.append(points)
            continue
        # Recheck edges between dense samples. Do not bridge rejected geometry.
        run=[]
        for p in points:
            stop()
            if not run:run=[p];continue
            bridge=search.segment(run[-1],p)
            if bridge is None:
                paths.append(run);run=[p]
            else:run.extend([*bridge,p])
        if run:paths.append(run)
    return [p for p in paths if any(q.get("atx_pose_ids") for q in p)]


def recover_ranked_geometry(catalogue,vertices,faces,labels,allowed,profile,spacing,tilt,gid,stop,progress):
    """Recover one requested group only, preserving saved ATX controls.

    Missing surfaces or failed local regeneration are reported rather than
    discarding the entire group. A geometry-only recovery never confers IK pass.
    """
    v,f=np.asarray(vertices,float),np.asarray(faces,int)
    labels,allowed=np.asarray(labels,int),np.asarray(allowed,bool)
    poses=[p for p in catalogue["poses"] if p["group_id"]==gid]
    info=group_availability(catalogue).get(gid)
    if not poses or not info:raise ValueError("No saved ATX poses for selected group.")
    patches={int(k) for k,g in catalogue["surface_groups"].items() if int(g)==gid}
    eligible=positive_window_ids(catalogue)
    cross=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
    norms=np.linalg.norm(cross,axis=1)
    methods={int(k):m for k,m in catalogue["surface_methods"].items()}
    internal={}
    for patch in patches:
        stop()
        method=methods[patch]
        internal[patch]=(method.startswith("internal_") or
            (method!="contour" and detect_bore(v,f,np.flatnonzero((labels==patch)&(norms>1e-12)),cross,norms) is not None))
    search=ConnectionSearch(v,f,labels,allowed,{p for p in patches if not internal[p]},profile,spacing,tilt,stop)
    strokes=[]; geometry_missing=[]; recovered=set();guide_missing=[]
    for patch in sorted(patches):
        stop()
        original=[p for p in poses if p["surface_id"]==patch]
        # Keep even unresolved anchors as separators in full local CAD guides;
        # rank_group will require a common sampled pass window for every anchor.
        if internal[patch]:
            anchors=[dict(p,atx_pose_ids=[p["pose_id"]]) for p in original]
        else:
            anchors=[]
            for p in original:
                a=exact_anchor(p,search)
                if a is not None:anchors.append(a)
        viable={a["atx_pose_ids"][0] for a in anchors}&eligible
        if not viable:
            geometry_missing.append(patch)
            progress(f"[ATX RECOVERY] Surface {patch}: no saved poses with a checked positive X interval.")
            continue
        # Optional local geometry preserves complete circles and existing
        # contour topology when possible; failure is isolated to this surface.
        raw=[]; rejected={}
        try:
            geom=generate(v,f,labels,allowed,[patch],profile,spacing,methods={patch:methods[patch]},
                geometry_tilt_deg=tilt,independent_poses=True,independent_spacing_mm=spacing,
                independent_anchors={patch:original},surface=search.surface,clearance=search.clearance,
                cancel=stop,progress=lambda _:None)
            raw=geom["strokes"]; rejected=geom["rejected"]
            if geom["rejected"]:
                progress(f"[ATX RECOVERY] Surface {patch}: local guide rejected samples {geom['rejected']}; recovering checked runs.")
        except (ValueError,TimeoutError) as exc:
            progress(f"[ATX RECOVERY] Surface {patch}: local guide unavailable ({exc}); preserving saved exterior poses.")
        paths=_local_guides(raw,anchors,patch,search,internal[patch],stop)
        if internal[patch]:
            matched={i for path in paths for p in path for i in p.get("atx_pose_ids",[])}
            if not raw or matched!={p["pose_id"] for p in original} or any(rejected.values()):
                # Never substitute exterior interpolation or incomplete bore
                # insertion validation for missing saved controls.
                paths=[]
        else:
            # If a saved control was lost in local regeneration, the guide
            # cannot prove the complete original topology. Fall back to exact
            # anchors for this patch rather than silently skipping that control.
            matched={i for path in paths for p in path for i in p.get("atx_pose_ids",[])}
            expected={a["atx_pose_ids"][0] for a in anchors}
            if matched!=expected or len(anchors)!=len(original):
                guide_missing.append(patch)
                paths=[]
                by_id={a["atx_pose_ids"][0]:a for a in anchors}
                run=[]
                for source in original:
                    stop()
                    p=by_id.get(source["pose_id"])
                    if p is None or p["atx_pose_ids"][0] not in viable:
                        if run:paths.append(run);run=[]
                        continue
                    if not run:run=[p];continue
                    bridge=search.connect(run[-1],p)
                    if bridge is None:
                        paths.append(run);run=[p]
                    elif np.linalg.norm(np.asarray(run[-1]["nozzle_mm"])-p["nozzle_mm"])<1e-8:
                        # Degenerate identical anchors: preserve both IDs.
                        run[-1]=dict(run[-1],atx_pose_ids=sorted(set(run[-1]["atx_pose_ids"]+p["atx_pose_ids"])))
                    else:run.extend([*bridge,p])
                if run:paths.append(run)
        retained=set()
        for path in paths:
            ids={i for p in path for i in p.get("atx_pose_ids",[])}
            if not ids&viable:continue
            retained.update(ids)
            strokes.append(dict(id=len(strokes)+1,group=gid,surface=patch,points=path,
                length_mm=arc(path),internal=internal[patch]))
        recovered.update(retained)
        if not retained:geometry_missing.append(patch)
        progress(f"[ATX RECOVERY] Surface {patch}: {len(retained&viable)}/{len(original)} saved poses retained with positive sampled X interval"
                 + ("; local anchor recovery." if patch in guide_missing else "."))
    if not strokes:
        raise ValueError(f"Group {gid}: no recoverable checked ATX pose runs; surfaces {sorted(patches)} remain unplanned.")
    windows=[w for w in info["fully_available_x_m"] if w[1]>w[0]+1e-9]
    if recovered!={p["pose_id"] for p in poses}:windows=[]
    return dict(group=gid,pose_count=info["total"],windows=windows,strokes=strokes,
                recovery_missing_surfaces=geometry_missing,anchor_recovery_surfaces=guide_missing),search
