#!/usr/bin/env python3
"""Robot 1 fixed-X controller: simulation execution or read-only hardware preflight.

The original CSV controller is unchanged. Never silently use a different IK
branch, skip a group, or fall back to the original controller on rejection.
"""
import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
from scipy.spatial.transform import Rotation
import signal
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"reachability"))
from Axial_IK import AxialIK
from Painting_Plan import model_signature
from Painting_Limits import LIMIT_KEYS, resolve_joint_limits
from Painting_Timing import (PlanRejected, TransferPathRejected, clean_positions, retime,
                             validation_samples, validate_paint_geometry, checked_transfer, retime_transfer_scurve)

JOINTS=[f"openarmx_left_joint{i}" for i in range(1,8)]
FRAME="openarmx_body_link0"
TIP="openarmx_left_hand_tcp"
GROUP="left_arm"
MESH_ID="pump_collision"
START_TOL=0.001  # rad; conservative start-state gate
READY_POSITION_MARGIN=0.01  # rad; engineering screening margin, not a safety rating
STATIONARY_VELOCITY_TOL=0.01  # rad/s; strict instantaneous feedback gate
READONLY_FEEDBACK_WINDOW=4.0  # seconds; commissioning analysis only
READONLY_FEEDBACK_CHECKPOINTS=(READONLY_FEEDBACK_WINDOW,6.0,8.0)
READONLY_FEEDBACK_MIN_SAMPLES=100
READONLY_FEEDBACK_MAX_GAP=0.1  # seconds
APPROACH_PLANNER="OpenArmXValidatedApproach"
APPROACH_CONFIG={
    "type":"geometric::RRTConnect",
    "longest_valid_segment_fraction":"0.0001",
    "range":"0.25",
    "enforce_joint_model_state_space":"1",
}


def approach_config_matches(params):
    """MoveIt serializes planner parameters as strings; verify actual values."""
    if len(params.keys)!=len(params.values) or len(set(params.keys))!=len(params.keys):
        return False
    live=dict(zip(params.keys,params.values))
    try:
        return (live.get("type")==APPROACH_CONFIG["type"]
                and float(live["longest_valid_segment_fraction"])==float(APPROACH_CONFIG["longest_valid_segment_fraction"])
                and float(live["range"])==float(APPROACH_CONFIG["range"])
                and live.get("enforce_joint_model_state_space")=="1")
    except (KeyError,ValueError,TypeError):
        return False


def compress_collinear_edges(points):
    """Remove only redundant points on straight, monotonic spray-off edges.

    Dense OMPL interpolation otherwise adds unnecessary stops if the exact
    rest-to-rest fallback is needed. Retimed output is independently checked.
    """
    q=clean_positions(points)
    if len(q)<3:
        return q
    kept=[0]
    for end in range(2,len(q)):
        a=kept[-1]
        delta=q[end]-q[a]
        norm=float(delta@delta)
        if norm<=1e-20:
            kept.append(end-1)
            continue
        intermediate=q[a+1:end]
        fraction=(intermediate-q[a])@delta/norm
        error=intermediate-(q[a]+fraction[:,None]*delta)
        if (np.max(np.abs(error))>1e-9 or np.any(fraction<0.) or np.any(fraction>1.)
                or np.any(np.diff(fraction)<0.)):
            kept.append(end-1)
    kept.append(len(q)-1)
    return q[kept]




def limit_parameter_snapshot(names,values,PT):
    """ROS ParameterValue is variant storage; compare only the selected field.

    Preserve every parameter's type and exact active value, including unset
    flags. Inactive union fields are not valid parameter data. Nonfinite double
    payloads are represented stably; resolve_joint_limits still rejects any
    nonfinite active bound used for motion.
    """
    if len(names)!=len(values) or len(set(names))!=len(names):
        raise PlanRejected("Incomplete or duplicate live joint-limit parameters")
    snapshot={}
    for name,value in zip(names,values):
        typ=value.type
        if typ==PT.PARAMETER_NOT_SET:
            item=("NOT_SET",None)
        elif typ==PT.PARAMETER_BOOL:
            item=("BOOL",value.bool_value)
        elif typ==PT.PARAMETER_INTEGER:
            item=("INTEGER",value.integer_value)
        elif typ==PT.PARAMETER_DOUBLE:
            number=float(value.double_value)
            item=("DOUBLE",number if math.isfinite(number) else repr(number))
        else:
            raise PlanRejected(f"{name}: unexpected live joint-limit parameter type {typ}")
        snapshot[name]=item
    return snapshot


def robot_parameter_snapshot(names,values,PT):
    """Read model and limits from one response, without weakening URDF checks."""
    if len(values)!=len(names)+1:
        raise PlanRejected("Incomplete live robot model/limit parameters")
    description=values[0]
    if description.type!=PT.PARAMETER_STRING or not description.string_value.strip():
        raise PlanRejected("Missing or invalid live robot_description string")
    urdf=description.string_value
    return urdf,limit_parameter_snapshot(names,values[1:],PT)


def assert_robot_parameters_unchanged(expected_urdf,expected_limits,actual_urdf,actual_limits):
    # Full robot description, not just the TCP chain: collision link geometry
    # or other joints must not change underneath the checked trajectory.
    if actual_urdf!=expected_urdf:
        digest=lambda value:hashlib.sha256(value.encode()).hexdigest()
        raise PlanRejected("Live robot_description changed since preflight: "
                           f"SHA256 {digest(expected_urdf)} -> {digest(actual_urdf)}")
    changed=sorted(name for name in expected_limits.keys()|actual_limits.keys()
                   if expected_limits.get(name)!=actual_limits.get(name))
    if changed:
        detail="; ".join(f"{name}: {expected_limits.get(name)} -> {actual_limits.get(name)}"
                         for name in changed[:8])
        if len(changed)>8:
            detail+=f"; {len(changed)-8} more changed parameters"
        raise PlanRejected("Live joint limits changed since preflight: "+detail)



def _scene_fields(value):
    """Deterministic ROS field values, not CDR bytes (which include padding).

    Only Header.stamp is ignored. Geometry, frame IDs, object contents and
    unknown message fields are kept; unrecognised types fail closed.
    """
    if hasattr(value, "get_fields_and_field_types"):
        fields=value.get_fields_and_field_types()
        return {name: _scene_fields(getattr(value,name))
                for name in fields
                if not (name=="stamp" and "frame_id" in fields
                        and set(fields)=={"stamp","frame_id"})}
    if isinstance(value,(str,bool,int,float)) or value is None:
        return 0.0 if isinstance(value,float) and value==0.0 else value
    if isinstance(value,(list,tuple)):
        return [_scene_fields(item) for item in value]
    if hasattr(value,"tolist"):
        return _scene_fields(value.tolist())
    if isinstance(value,(bytes,bytearray)):
        return list(value)
    raise PlanRejected(f"Unsupported scene field type: {type(value).__name__}")


def scene_fingerprints(scene):
    """Exact collision-relevant snapshots, individually labelled for diagnostics."""
    parts={}
    def put(label,value):
        if label in parts:
            raise PlanRejected(f"Duplicate planning scene component: {label}")
        try:
            payload=json.dumps(_scene_fields(value),sort_keys=True,
                               separators=(",",":"),allow_nan=False)
        except (ValueError,TypeError) as exc:
            raise PlanRejected(f"Invalid planning scene component: {label}") from exc
        parts[label]=hashlib.sha256(payload.encode()).hexdigest()

    # Keyed entries are independent of publication/iteration order. Never sort
    # vertices, triangles, mesh poses, or other index-associated geometry.
    for obj in scene.world.collision_objects:
        put(f"world object {obj.id}",obj)
    put("octomap",scene.world.octomap)
    for name in scene.world.get_fields_and_field_types():
        if name not in ("collision_objects","octomap"):
            put(f"world {name}",getattr(scene.world,name))
    acm=scene.allowed_collision_matrix
    names=list(acm.entry_names)
    defaults=list(acm.default_entry_names)
    if (len(set(names))!=len(names) or len(acm.entry_values)!=len(names)
            or any(len(row.enabled)!=len(names) for row in acm.entry_values)
            or len(set(defaults))!=len(defaults)
            or len(acm.default_entry_values)!=len(defaults)):
        raise PlanRejected("Malformed planning scene allowed collision matrix")
    idx=sorted(range(len(names)),key=names.__getitem__)
    put("allowed collision matrix",
        [[names[i] for i in idx],
         [[acm.entry_values[i].enabled[j] for j in idx] for i in idx],
         sorted(zip(defaults,acm.default_entry_values))])
    for name in acm.get_fields_and_field_types():
        if name not in ("entry_names","entry_values","default_entry_names","default_entry_values"):
            put(f"allowed collision matrix {name}",getattr(acm,name))
    for tf in scene.fixed_frame_transforms:
        put(f"fixed transform {tf.header.frame_id} -> {tf.child_frame_id}",tf)
    for link in scene.link_padding:
        put(f"link padding {link.link_name}",link)
    for link in scene.link_scale:
        put(f"link scale {link.link_name}",link)
    for obj in scene.robot_state.attached_collision_objects:
        put(f"attached object {obj.object.id}",obj)
    state=scene.robot_state.joint_state
    if len(state.name)!=len(state.position) or len(set(state.name))!=len(state.name):
        raise PlanRejected("Invalid planning scene joint state")
    for name,position in zip(state.name,state.position):
        if name not in JOINTS:
            put(f"other joint {name}",position)
    # Multi-DOF transforms can affect collisions; twist and wrench are not
    # geometry. Retain the coordinate frame and any unknown fields.
    md=scene.robot_state.multi_dof_joint_state
    if len(md.joint_names)!=len(md.transforms) or len(set(md.joint_names))!=len(md.joint_names):
        raise PlanRejected("Invalid planning scene multi-DOF state")
    for name,transform in zip(md.joint_names,md.transforms):
        put(f"multi-DOF joint {name}",transform)
    for name in md.get_fields_and_field_types():
        if name not in ("joint_names","transforms","twist","wrench"):
            put(f"multi-DOF {name}",getattr(md,name))
    return parts


def assert_scene_unchanged(expected,actual,context):
    changed=sorted(key for key in expected.keys()|actual.keys()
                   if expected.get(key)!=actual.get(key))
    if changed:
        raise PlanRejected(f"Planning scene changed {context}: "+", ".join(changed))

def load_job(csv_path):
    csv_path=Path(csv_path)
    data=json.loads(Path(str(csv_path)+".plan.json").read_text(encoding="utf-8"))
    if (data.get("schema")!=1 or data.get("status")!="JOINT_GEOMETRY_ONLY"
            or data.get("frame")!=FRAME or data.get("joint_names")!=JOINTS
            or data.get("robot")!="robot1"
            or data.get("csv_sha256")!=hashlib.sha256(csv_path.read_bytes()).hexdigest()):
        raise PlanRejected("Stale or incompatible plan; reanalyse and export the exact CSV")
    with csv_path.open(newline="",encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    groups={}
    previous=None
    for r in rows:
        gid=r["group_id"]
        if gid!=previous and gid in groups:
            raise PlanRejected("Non-contiguous CSV group")
        groups.setdefault(gid,[]).append([float(r[k]) for k in ("x","y","z","qx","qy","qz","qw")])
        previous=gid
    sections=data["sections"]
    if not sections or list(groups)!=[str(g["group_id"]) for g in sections]:
        raise PlanRejected("CSV group order/count mismatch")
    for index,section in enumerate(sections):
        p=np.asarray(groups[str(section["group_id"])])
        q=np.asarray(section["poses"])
        if (p.shape!=q.shape or len(p)<2 or not np.isfinite(p).all()
                or not np.isfinite(q).all() or np.max(np.linalg.norm(p[:,:3]-q[:,:3],axis=1))>1e-6
                or np.min(np.abs(np.sum(p[:,3:]*q[:,3:],axis=1)))<1-1e-7):
            raise PlanRejected("CSV pose mismatch")
        segments=section["segments"]
        if not segments or [s["kind"] for s in segments]!=["transfer"]*(len(segments)-1)+["paint"]:
            raise PlanRejected("Missing painting or invalid transfer sequence")
        policy=section.get("entry_policy")
        if policy is not None and (policy!="plan_at_runtime" or index==0 or len(segments)!=1):
            raise PlanRejected("Invalid inter-group entry policy")
        for segment in segments:
            clean_positions(segment["positions"])
    speed=float(data["painting_speed_mm_s"])
    if not math.isfinite(speed) or speed<=0 or not math.isfinite(float(data["world_x_m"])):
        raise PlanRejected("Invalid painting speed or product position")
    return data


def expected_stl(path, job):
    """Use exactly the same mesh loader, units and CAD origin as RViz."""
    import trimesh
    path=Path(path)
    if not path.is_file() or path.suffix.lower()!=".stl":
        raise PlanRejected("Load a valid product STL in Control Station")
    mesh=trimesh.load(str(path),force="mesh",process=True)
    if not isinstance(mesh,trimesh.Trimesh):
        raise PlanRejected("Invalid product STL")
    vertices=np.asarray(mesh.vertices,dtype=float)*.001
    faces=np.asarray(mesh.faces)
    if (not len(vertices) or not len(faces) or not np.isfinite(vertices).all()
            or not mesh.is_watertight or np.any(mesh.area_faces<=0)):
        raise PlanRejected("Selected product STL must be a closed, nondegenerate collision mesh")
    matrix=np.asarray(job["robot_product_transform"],dtype=float)
    if (matrix.shape!=(4,4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3],[0,0,0,1],atol=1e-8)
            or not np.allclose(matrix[:3,:3].T@matrix[:3,:3],np.eye(3),atol=1e-7)
            or not np.isclose(np.linalg.det(matrix[:3,:3]),1.,atol=1e-7)):
        raise PlanRejected("Invalid analysed product pose")
    return vertices@matrix[:3,:3].T+matrix[:3,3],faces


MESH_TOL_M=1e-7  # existing per-coordinate tolerance: 0.0001 mm


def compare_meshes(actual, actual_faces, expected, expected_faces):
    """Compare every live vertex and face without fragile float sorting.

    MoveIt may reorder vertex indices. Match vertices within the original
    per-coordinate tolerance, then compare integer triangle multisets. A
    non-bijective mapping (including ambiguous coincident vertices) fails.
    """
    from scipy.spatial import cKDTree
    if (actual.shape!=expected.shape or actual_faces.shape!=expected_faces.shape
            or not np.issubdtype(actual_faces.dtype,np.integer)
            or not np.isfinite(actual).all() or np.any(actual_faces<0)
            or np.any(actual_faces>=len(actual))):
        return False,"invalid mesh dimensions, indices or coordinates"
    if np.array_equal(actual_faces,expected_faces) and np.allclose(
            actual,expected,atol=MESH_TOL_M,rtol=0):
        return True,"identical vertex/triangle ordering within tolerance"
    # Chebyshev distance matches the original numpy allclose coordinate test.
    distances,mapping=cKDTree(expected).query(actual,k=1,p=np.inf)
    worst=float(np.max(distances))
    outside=int(np.count_nonzero(distances>MESH_TOL_M))
    if outside:
        return False,(f"{outside}/{len(actual)} vertices outside tolerance; "
                      f"maximum nearest-vertex coordinate error {worst*1000:.6f} mm "
                      f"(limit {MESH_TOL_M*1000:.6f} mm)")
    if len(np.unique(mapping))!=len(expected):
        return False,"non-bijective vertex mapping (duplicate or ambiguous geometry)"
    def canonical_faces(faces):
        ordered=np.sort(faces,axis=1)
        return ordered[np.lexsort(ordered.T[::-1])]
    if not np.array_equal(canonical_faces(mapping[actual_faces]),canonical_faces(expected_faces)):
        return False,"vertices match but triangle connectivity/multiplicity differs"
    return True,f"all vertices and triangles match; max coordinate error {worst*1000:.6f} mm"


def meshes_match(actual, actual_faces, expected, expected_faces):
    return compare_meshes(actual, actual_faces, expected, expected_faces)[0]


def product_pose_diagnostics(expected_matrix, live_matrix):
    """Report composed live and analysed transforms in the same robot frame."""
    expected_matrix=np.asarray(expected_matrix,dtype=float)
    translation=live_matrix[:3,3]-expected_matrix[:3,3]
    angle=Rotation.from_matrix(expected_matrix[:3,:3].T@live_matrix[:3,:3]).magnitude()
    expected_rpy=Rotation.from_matrix(expected_matrix[:3,:3]).as_euler("xyz",degrees=True)
    live_rpy=Rotation.from_matrix(live_matrix[:3,:3]).as_euler("xyz",degrees=True)
    return (f"Analysed XYZ={np.round(expected_matrix[:3,3],9).tolist()} m, "
            f"RPY={np.round(expected_rpy,6).tolist()} deg; "
            f"live mesh XYZ={np.round(live_matrix[:3,3],9).tolist()} m, "
            f"RPY={np.round(live_rpy,6).tolist()} deg; "
            f"frame translation delta={np.linalg.norm(translation)*1000:.6f} mm, "
            f"rotation delta={np.degrees(angle):.6f} deg")


def verify_fake_hardware_components(components):
    """Read the actual ROS control service on Humble and later releases.

    Humble exposes the loaded plugin as class_type. Newer releases expose
    plugin_name. Missing or unknown identity must never authorize motion.
    """
    allowed={"fake_components/GenericSystem","mock_components/GenericSystem"}
    if not components:
        raise PlanRejected("Simulation-only: no live hardware components")
    names=set()
    for component in components:
        plugin=getattr(component,"plugin_name",None)
        if not hasattr(component,"plugin_name"):
            plugin=getattr(component,"class_type",None)
        old_type=getattr(component,"class_type",None)
        if (plugin not in allowed
                or (old_type and old_type!=plugin)
                or getattr(getattr(component,"state",None),"label",None)!="active"):
            raise PlanRejected(
                f"Simulation-only: {getattr(component,'name','unknown')} "
                f"has unverified or inactive hardware plugin {plugin!r}")
        names.update(i.name.split("/")[0] for i in component.command_interfaces)
    if not set(JOINTS)<=names:
        raise PlanRejected("Fake hardware does not expose all Robot 1 joints")



def wait_for_real_robot_graph(get_names, wait, *, clock=time.monotonic,
                              timeout=8., stable_time=.3):
    """Wait for missing graph entries, never accept duplicate global names."""
    required=("move_group","controller_manager","left_joint_trajectory_controller")
    deadline=clock()+timeout
    stable_since=None
    while True:
        names=list(get_names())
        counts={name:names.count((name,"/")) for name in required}
        detail=", ".join(f"/{name}={count}" for name,count in counts.items())
        if any(count>1 for count in counts.values()):
            raise PlanRejected(f"Real preflight: ambiguous global controller/MoveIt nodes: {detail}")
        now=clock()
        if all(count==1 for count in counts.values()):
            if stable_since is None:
                stable_since=now
            if now-stable_since>=stable_time:
                return detail
        else:
            stable_since=None
        if now>=deadline:
            raise PlanRejected(f"Real preflight: missing or unstable global controller/MoveIt nodes "
                               f"after discovery wait: {detail}")
        wait()


def verify_real_preflight_hardware(components, expected_plugin):
    """Verify the operator-specified driver identity; this cannot authorize motion."""
    if (not isinstance(expected_plugin,str) or not expected_plugin.strip()
            or expected_plugin.startswith(("fake_components/","mock_components/"))):
        raise PlanRejected("Real preflight requires the exact deployed non-fake hardware plugin")
    required={j+"/position" for j in JOINTS}
    owners={}
    for component in components:
        claimed={i.name for i in component.command_interfaces}&required
        if not claimed:
            continue
        plugin=getattr(component,"plugin_name",None)
        if not hasattr(component,"plugin_name"):
            plugin=getattr(component,"class_type",None)
        old=getattr(component,"class_type",None)
        if (plugin!=expected_plugin or (old and old!=plugin)
                or getattr(getattr(component,"state",None),"label",None)!="active"):
            raise PlanRejected(f"Real preflight: unverified or inactive Robot 1 component {component.name}: {plugin!r}")
        for interface in claimed:
            if interface in owners:
                raise PlanRejected("Real preflight: duplicate Robot 1 position interface")
            owners[interface]=component.name
    if set(owners)!=required:
        raise PlanRejected("Real preflight: all seven Robot 1 position interfaces must be present")
    return tuple(sorted(set(owners.values())))


def feedback_arrays(msg):
    names=list(msg.name)
    if (len(names)!=len(set(names)) or len(msg.position)!=len(names)
            or len(msg.velocity)!=len(names) or not set(JOINTS)<=set(names)):
        raise PlanRejected("Real preflight: incomplete measured position/velocity feedback")
    p=np.asarray([msg.position[names.index(j)] for j in JOINTS],dtype=float)
    v=np.asarray([msg.velocity[names.index(j)] for j in JOINTS],dtype=float)
    if not np.isfinite(p).all() or not np.isfinite(v).all():
        raise PlanRejected("Real preflight: nonfinite measured position/velocity feedback")
    return p,v


def validate_stationary_feedback(msg,expected):
    p,v=feedback_arrays(msg)
    expected=np.asarray(expected,dtype=float)
    if expected.shape!=(len(JOINTS),) or not np.isfinite(expected).all():
        raise PlanRejected("Real preflight: invalid expected planning-scene joint state")
    delta=p-expected
    moving=np.flatnonzero(np.abs(v)>STATIONARY_VELOCITY_TOL)
    mismatched=np.flatnonzero(np.abs(delta)>START_TOL)
    reasons=[]
    if len(moving):
        reasons.append("measured velocity above stationary threshold "
                       f"{STATIONARY_VELOCITY_TOL:.6f} rad/s: " +
                       "; ".join(f"{JOINTS[i]}={v[i]:+.8f} rad/s" for i in moving))
    if len(mismatched):
        reasons.append("measured position differs from expected joint state "
                       f"(tolerance {START_TOL:.6f} rad): " +
                       "; ".join(f"{JOINTS[i]} measured={p[i]:+.8f}, "
                                 f"expected={expected[i]:+.8f}, delta={delta[i]:+.8f} rad"
                                 for i in mismatched))
    if reasons:
        raise PlanRejected("Real preflight: "+" | ".join(reasons))
    return float(np.max(np.abs(delta))),float(np.max(np.abs(v)))


class SustainedReportedVelocity(PlanRejected):
    """Position-bounded read-only sample window with unresolved mean velocity."""


def analyze_readonly_feedback_window(samples,expected):
    """Permit only no-motion planning against a bounded measured position window.

    An inconsistent instantaneous velocity channel is never declared resolved.
    The strict instantaneous gate is unchanged; window results are not motion
    authorization or a replacement for safety-rated stationary monitoring.
    """
    if len(samples)<READONLY_FEEDBACK_MIN_SAMPLES:
        raise PlanRejected("Real preflight: insufficient feedback window samples")
    t=np.asarray([x[0] for x in samples],dtype=float)
    if (not np.isfinite(t).all() or t[-1]-t[0]<READONLY_FEEDBACK_WINDOW
            or np.any(np.diff(t)<=0) or np.any(np.diff(t)>READONLY_FEEDBACK_MAX_GAP)):
        raise PlanRejected("Real preflight: incomplete or discontinuous joint feedback window")
    p=np.asarray([x[1] for x in samples],dtype=float)
    v=np.asarray([x[2] for x in samples],dtype=float)
    expected=np.asarray(expected,dtype=float)
    if (p.shape!=(len(t),len(JOINTS)) or v.shape!=p.shape
            or expected.shape!=(len(JOINTS),)
            or not np.isfinite(p).all() or not np.isfinite(v).all()
            or not np.isfinite(expected).all()):
        raise PlanRejected("Real preflight: malformed or nonfinite feedback window")
    error=np.max(np.abs(p-expected),axis=0)
    span=np.ptp(p,axis=0)
    mean_velocity=np.sum((v[1:]+v[:-1])*.5*np.diff(t)[:,None],axis=0)/(t[-1]-t[0])
    if np.any(error>START_TOL) or np.any(span>START_TOL):
        raise PlanRejected("Real preflight: positions changed or differ from expected state: "+
                           "; ".join(f"{JOINTS[i]} delta={error[i]:.8f}, span={span[i]:.8f} rad"
                                     for i in range(len(JOINTS))
                                     if error[i]>START_TOL or span[i]>START_TOL))
    if np.any(np.abs(mean_velocity)>STATIONARY_VELOCITY_TOL):
        raise SustainedReportedVelocity("Real preflight: sustained reported velocity: "+
                           "; ".join(f"{JOINTS[i]} mean={mean_velocity[i]:+.8f} rad/s"
                                     for i in range(len(JOINTS))
                                     if abs(mean_velocity[i])>STATIONARY_VELOCITY_TOL))
    peak=np.max(np.abs(v),axis=0)
    return dict(max_delta=float(np.max(error)),max_span=float(np.max(span)),
                max_mean_velocity=float(np.max(np.abs(mean_velocity))),
                max_velocity=float(np.max(peak)),
                velocity_unresolved=bool(np.any(peak>STATIONARY_VELOCITY_TOL)),
                sample_count=len(t),duration=float(t[-1]-t[0]))


def readonly_feedback_checkpoint(samples,expected,*,final,log=print):
    """Only extend for sustained reported velocity, with all samples retained."""
    try:
        return analyze_readonly_feedback_window(samples,expected)
    except SustainedReportedVelocity as exc:
        if final:
            raise
        log(f"[REAL FEEDBACK EXTENDING] {exc}; continuing the same continuous "
            "read-only window without changing thresholds.")
        return None


def assert_real_position_bounds(model,q,label):
    """Real preflight must not plan from a measured out-of-bounds state.

    The start-state agreement tolerance is not a joint-limit tolerance.
    Do not clip feedback, enlarge limits, or plan a physical recovery here.
    """
    q=np.asarray(q,dtype=float)
    lower=np.asarray(model.lower,dtype=float)
    upper=np.asarray(model.upper,dtype=float)
    shape=(len(JOINTS),)
    if (q.shape!=shape or lower.shape!=shape or upper.shape!=shape
            or not np.isfinite(q).all() or not np.isfinite(lower).all()
            or not np.isfinite(upper).all() or np.any(lower>upper)):
        raise PlanRejected(f"Real preflight: invalid position bounds or state for {label}")
    outside=np.flatnonzero((q<lower)|(q>upper))
    if len(outside):
        detail="; ".join(f"{JOINTS[i]} position={q[i]:+.9f} rad, "
                         f"allowed=[{lower[i]:+.9f}, {upper[i]:+.9f}] rad, "
                         f"outside by {max(lower[i]-q[i],q[i]-upper[i]):.9f} rad"
                         for i in outside)
        raise PlanRejected(f"Real preflight: {label} outside joint position limits: {detail}. "
                           "No approach planning attempted from an invalid state.")


def assert_ready_position_margin(model,q):
    assert_real_position_bounds(model,q,"Ready-position state")
    q=np.asarray(q,dtype=float)
    margins=np.minimum(q-np.asarray(model.lower),np.asarray(model.upper)-q)
    near=np.flatnonzero(margins<READY_POSITION_MARGIN)
    if len(near):
        raise PlanRejected(f"Ready position: insufficient interior margin (required {READY_POSITION_MARGIN:.3f} rad): "+
                           "; ".join(f"{JOINTS[i]} margin={margins[i]:.9f} rad" for i in near))
    return float(np.min(margins))


def same(a,b):
    return np.max(np.abs(np.asarray(a)-np.asarray(b)))<=START_TOL


class ApproachCandidateRejected(TransferPathRejected):
    """A spray-off candidate was infeasible, not a service/cancellation failure."""


def exact_q(a,b):
    return np.max(np.abs(np.asarray(a)-np.asarray(b)))<=1e-8


def shortcut_variants(points, velocity, *, limit=3):
    """Propose a bounded number of shorter spray-off paths; not collision claims.

    Rank shortcuts by velocity-weighted joint travel. Every proposed path must
    subsequently pass the same full spline timing and live collision preflight.
    Endpoints remain exact; the unmodified RRT path is retained as fallback.
    """
    q=compress_collinear_edges(points)
    if len(q)<4:
        return []
    velocity=np.asarray(velocity,float)
    if velocity.shape!=(7,) or not np.isfinite(velocity).all() or np.any(velocity<=0):
        raise PlanRejected("Missing live transfer velocity limits")
    # Bound combinatorial work even for dense planner results.
    anchors=np.unique(np.linspace(0,len(q)-1,min(24,len(q)),dtype=int))
    edge_cost=np.linalg.norm(np.diff(q,axis=0)/velocity,axis=1)
    prefix=np.r_[0.,np.cumsum(edge_cost)]
    ranked=[]
    for i in anchors:
        for j in anchors:
            if j<=i+1 or (i==0 and j==len(q)-1):
                continue
            estimate=prefix[-1]-(prefix[j]-prefix[i])+np.linalg.norm((q[j]-q[i])/velocity)
            saving=prefix[-1]-estimate
            if saving>1e-10:
                ranked.append((estimate,-(j-i),i,j))
    ranked.sort()
    variants=[]
    seen={q.tobytes()}
    for _,__,i,j in ranked:
        candidate=compress_collinear_edges(np.concatenate((q[:i+1],q[j:])))
        key=candidate.tobytes()
        if len(candidate)<3 or key in seen:
            continue
        seen.add(key)
        variants.append(candidate)
        if len(variants)>=limit:
            break
    return variants


def optimize_group_transfer(start, target, approach, prepare, velocity, *, log=print):
    """Direct synchronized transfer first; otherwise compare verified detours.

    Only actual collision/dynamic candidate rejections trigger recovery.
    Service errors, cancellation and malformed jobs remain hard failures.
    """
    start,target=np.asarray(start),np.asarray(target)
    def checked(points):
        q=clean_positions(points)
        if not exact_q(q[0],start) or not exact_q(q[-1],target):
            raise ApproachCandidateRejected("Incorrect optimized transfer endpoints")
        plan=prepare(q,None)
        if plan is None or not exact_q(plan["positions"][0],start) or not exact_q(plan["positions"][-1],target):
            raise ApproachCandidateRejected("Invalid optimized transfer result")
        duration=float(plan["duration"])
        if not math.isfinite(duration) or duration<=0:
            raise ApproachCandidateRejected("Invalid optimized transfer duration")
        return plan
    try:
        direct=checked([start,target])
        log(f"[INTERGROUP OPT] Direct joint transfer passed: {direct['duration']:.3f}s; no RRT detour.")
        return direct
    except ApproachCandidateRejected as exc:
        last_error=exc
        log(f"[INTERGROUP OPT] Direct transfer rejected: {exc}; planning a detour.")
    for attempt in range(3):
        reverse=attempt==1
        points=approach(target,start) if reverse else approach(start,target)
        if points is None:
            last_error=ApproachCandidateRejected("MoveIt did not return an exact joint transfer")
            continue
        if reverse:
            points=list(reversed(points))
        q=compress_collinear_edges(points)
        if not exact_q(q[0],start) or not exact_q(q[-1],target):
            last_error=ApproachCandidateRejected("Incorrect detour endpoints")
            continue
        # The straight route already failed. There is no point validating it
        # twice with the same scene and interpolation.
        if len(q)<3:
            continue
        valid=[]
        variants=shortcut_variants(q,velocity)
        for name,candidate in [("RRT baseline",q)]+[(f"shortcut {i+1}",p) for i,p in enumerate(variants)]:
            if len(candidate)<3:
                continue
            try:
                plan=checked(candidate)
                stops=int(np.sum(np.linalg.norm(np.asarray(plan["velocities"])[1:-1],axis=1)<1e-8))
                valid.append((name,plan,stops))
                log(f"[INTERGROUP OPT] {name}: {plan['duration']:.3f}s; {stops} internal stationary knots.")
            except ApproachCandidateRejected as exc:
                last_error=exc
                log(f"[INTERGROUP OPT] {name} rejected: {exc}")
        if valid:
            fastest=min(float(item[1]["duration"]) for item in valid)
            # Prefer fewer intermediate stops if the runtime is within 5%
            # of the fastest validated path; otherwise prefer speed.
            pool=[item for item in valid if item[1]["duration"]<=1.05*fastest]
            name,plan,stops=min(pool,key=lambda item:(item[2],item[1]["duration"]))
            log(f"[INTERGROUP OPT] Selected {name}: {plan['duration']:.3f}s; {stops} internal stops.")
            return plan
    raise ApproachCandidateRejected(f"No collision-valid inter-group transfer: {last_error}") from last_error


def first_group_entry(section, initial, approach, prepare, *, initial_group=True, intergroup_optimizer=None):
    """Reuse the recorded spray-off geometry before asking MoveIt to replan.

    Only a short, live-validated connection or a new spray-off path is allowed.
    The selected painting joint branch is never replaced. All returned
    segments still go through full preflight before any execution.
    """
    gid=section["group_id"]
    segments=section["segments"]
    target=clean_positions(segments[-1]["positions"])[0]
    paths=[clean_positions(seg["positions"]) for seg in segments[:-1]]
    # Subsequent groups must have a structurally continuous exported path.
    # Legacy jobs must be continuous. New paint-only groups explicitly
    # request a separate live-validated connector to their first joint state.
    runtime_entry=section.get("entry_policy")=="plan_at_runtime"
    if runtime_entry and (initial_group or paths):
        raise PlanRejected(f"Group {gid}: invalid runtime entry policy")
    if not initial_group and not runtime_entry and not exact_q(initial,paths[0][0] if paths else target):
        raise PlanRejected(f"Group {gid}: disconnected selected joint path")
    if exact_q(initial,target) and (initial_group or not paths):
        return [],np.asarray(initial)
    if runtime_entry and intergroup_optimizer is not None:
        try:
            item=intergroup_optimizer(np.asarray(initial),target)
        except ApproachCandidateRejected as exc:
            raise PlanRejected(f"Group {gid} spray-off transfer failed: {exc}") from exc
        if item is None or not exact_q(item["positions"][0],initial) or not exact_q(item["positions"][-1],target):
            raise PlanRejected(f"Group {gid}: optimizer returned incorrect transfer endpoints")
        return [("transfer",gid,item)],item["positions"][-1]
    for first,second in zip(paths,paths[1:]+[np.asarray([target])]):
        if not exact_q(first[-1],second[0]):
            raise PlanRejected(f"Group {gid}: disconnected recorded approach")
    def append(queue, kind, points, start, end):
        if not exact_q(points[0],start) or not exact_q(points[-1],end):
            raise ApproachCandidateRejected(f"{kind}: incorrect candidate endpoints")
        item=prepare(points,None)
        if item is None:
            if exact_q(start,end):
                return np.asarray(start)
            raise ApproachCandidateRejected(f"{kind}: empty candidate")
        if not exact_q(item["positions"][0],start) or not exact_q(item["positions"][-1],end):
            raise ApproachCandidateRejected(f"{kind}: retimed endpoint mismatch")
        queue.append((kind,gid,item))
        return item["positions"][-1]

    def connector(queue,start,end,*,reverse=False):
        if exact_q(start,end):
            return np.asarray(start)
        points=approach(end,start) if reverse else approach(start,end)
        if reverse and points is not None:
            points=list(reversed(points))
        if points is None:
            raise ApproachCandidateRejected("MoveIt did not return an exact joint approach")
        return append(queue,"approach" if initial_group else "transfer",np.asarray(points),start,end)

    if paths:
        try:
            # If the robot is already at or very close to a saved path point,
            # resume the remaining spray-off path; validate the tiny bridge too.
            matches=[(i,k) for i,path in enumerate(paths)
                     for k,q in enumerate(path) if same(initial,q)]
            queue=[]
            current=np.asarray(initial)
            if not initial_group:
                # Preserve the complete recorded inter-group transfer unless
                # live validation rejects it. Never skip ahead on a later loop.
                remaining=paths
            elif matches:
                i,k=matches[-1]
                remaining=[paths[i][k:],*paths[i+1:]]
                if not exact_q(current,remaining[0][0]):
                    remaining[0]=np.vstack([current,remaining[0]])
                print(f"[APPROACH] Reusing recorded transfer {i+1}/{len(paths)} "
                      f"from point {k+1}.",flush=True)
            else:
                print("[APPROACH] Connecting current state to recorded spray-off entry.",flush=True)
                current=connector(queue,current,paths[0][0])
                remaining=paths
            for path in remaining:
                current=append(queue,"transfer",path,current,path[-1])
            if not exact_q(current,target):
                raise ApproachCandidateRejected("Recorded path does not end at painting start")
            return queue,current
        except ApproachCandidateRejected as exc:
            label="APPROACH" if initial_group else f"TRANSFER TO GROUP {gid}"
            print(f"[{label}] Recorded spray-off path rejected: {exc}; trying direct joint planning.",flush=True)
    # Retain the former direct-to-painting-start option as a fallback only.
    label="APPROACH" if initial_group else f"TRANSFER TO GROUP {gid}"
    print(f"[{label}] Planning spray-off motion to exact next painting joint state.",flush=True)
    # A valid OMPL response can still fail the stricter interpolation checks.
    # Try bounded fresh spray-off plans, never a different painting joint state.
    for attempt in range(3):
        queue=[]
        try:
            # Search from the tight painting endpoint on the second attempt.
            # Static-scene joint edges are reversible; the actual forward path
            # must still pass the same endpoint, timing and collision checks.
            reverse=attempt==1
            if reverse:
                print(f"[{label}] Planning reverse spray-off path, then validating forward motion.",flush=True)
            current=connector(queue,np.asarray(initial),target,reverse=reverse)
            return queue,current
        except ApproachCandidateRejected as exc:
            last_error=exc
            print(f"[{label}] Direct joint candidate {attempt+1}/3 rejected: {exc}",flush=True)
    failure="Initial joint-space approach" if initial_group else f"Group {gid} spray-off transfer"
    raise PlanRejected(f"{failure} failed: {last_error}") from last_error


def make_queue(job, initial, approach, prepare, *, intergroup_optimizer=None):
    """No motion here. Only spray-off approaches/transfers may be replanned."""
    queue=[]
    current=np.asarray(initial)
    for i,section in enumerate(job["sections"]):
        segments=section["segments"]
        entry,current=first_group_entry(section,current,approach,prepare,initial_group=(i==0),
                                        intergroup_optimizer=intergroup_optimizer)
        queue.extend(entry)
        segments=segments[-1:]
        for segment in segments:
            points=clean_positions(segment["positions"])
            if not exact_q(current,points[0]):
                raise PlanRejected(f"Group {section['group_id']}: disconnected selected joint path")
            paint=segment["kind"]=="paint"
            item=prepare(points,section["poses"] if paint else None)
            if item is None:
                if paint:
                    raise PlanRejected("Empty painting trajectory")
                continue
            queue.append((segment["kind"],section["group_id"],item))
            current=item["positions"][-1]
    if sum(k=="paint" for k,_,_ in queue)!=len(job["sections"]):
        raise PlanRejected("Incomplete painting plan")
    return queue


class Runtime:
    def __init__(self, args):
        import rclpy
        from rclpy.action import ActionClient
        from controller_manager_msgs.srv import ListHardwareComponents, ListControllers
        from rcl_interfaces.srv import GetParameters
        from moveit_msgs.srv import GetPlanningScene, GetStateValidity, GetMotionPlan, GetPlannerParams, SetPlannerParams
        from moveit_msgs.action import ExecuteTrajectory
        from moveit_msgs.msg import RobotTrajectory
        from std_msgs.msg import String
        self.ros=rclpy
        self.node=rclpy.create_node("openarmx_validated_painting")
        self.args=args
        self.real_preflight=bool(getattr(args,"preflight_real",False))
        self.cancel=False
        self.active=None
        self.clients={}
        for typ,name in [(ListHardwareComponents,"/controller_manager/list_hardware_components"),
                         (GetParameters,"/move_group/get_parameters"),
                         (GetParameters,"/left_joint_trajectory_controller/get_parameters"),
                         (ListControllers,"/controller_manager/list_controllers"),
                         (GetPlanningScene,"/get_planning_scene"),
                         (GetStateValidity,"/check_state_validity"),
                         (GetMotionPlan,"/plan_kinematic_path"),
                         (GetPlannerParams,"/get_planner_params"),
                         (SetPlannerParams,"/set_planner_params")]:
            if self.real_preflight and name=="/set_planner_params":
                continue
            self.clients[name]=self.node.create_client(typ,name)
        # Hardware preflight has no execution client or control/monitor publishers.
        self.executor=None
        self.status=None
        self.monitor=None
        if not self.real_preflight:
            self.executor=ActionClient(self.node,ExecuteTrajectory,"/execute_trajectory")
            self.status=self.node.create_publisher(String,"/monitor_status",10)
            self.monitor=self.node.create_publisher(RobotTrajectory,"/monitored_trajectory",10)
        else:
            from sensor_msgs.msg import JointState
            from rclpy.qos import qos_profile_sensor_data
            self.measured_state=None
            self.measured_subscription=self.node.create_subscription(
                JointState,"/joint_states",self._measured_state_callback,qos_profile_sensor_data)
        from tf2_ros import Buffer, TransformListener
        self.tf=Buffer()
        self.tf_listener=TransformListener(self.tf,self.node)

    def emit(self,event,message,extra=None):
        from std_msgs.msg import String
        print(f"[MONITOR] {event}: {message}",flush=True)
        if getattr(self,"real_preflight",False):
            return
        m=String()
        m.data=json.dumps(dict(event=event,message=message,extra=json.dumps(extra or {}),
                               stamp=self.node.get_clock().now().nanoseconds*1e-9))
        self.status.publish(m)

    def check_cancel(self):
        if self.cancel or not self.ros.ok():
            raise PlanRejected("Cancelled")

    def call(self,name,request,timeout=15.):
        self.check_cancel()
        client=self.clients[name]
        if not client.wait_for_service(timeout_sec=timeout):
            raise PlanRejected(f"Service unavailable: {name}")
        future=client.call_async(request)
        deadline=time.monotonic()+timeout
        while not future.done():
            self.check_cancel()
            if time.monotonic()>deadline:
                raise PlanRejected(f"Service timeout: {name}")
            self.ros.spin_once(self.node,timeout_sec=.05)
        value=future.result()
        if value is None:
            raise PlanRejected(f"No response: {name}")
        return value

    def verify_simulation(self):
        from controller_manager_msgs.srv import ListHardwareComponents
        components=self.call("/controller_manager/list_hardware_components",ListHardwareComponents.Request()).component
        verify_fake_hardware_components(components)
        self.verify_trajectory_controller()

    def verify_real_preflight(self):
        from controller_manager_msgs.srv import ListHardwareComponents
        components=self.call("/controller_manager/list_hardware_components",ListHardwareComponents.Request()).component
        owners=verify_real_preflight_hardware(components,self.args.expected_hardware_plugin)
        self.verify_trajectory_controller()
        print(f"[REAL PREFLIGHT] Identified {self.args.expected_hardware_plugin}: {', '.join(owners)}; no motion permission.",flush=True)

    def _measured_state_callback(self,msg):
        self.measured_state=(time.monotonic(),msg)

    def verify_measured_stationary(self,expected):
        # Only called in the no-motion real preflight. Capture independent
        # timestamped feedback over a full window, not a single noisy sample.
        if not self.real_preflight:
            raise PlanRejected("Read-only feedback analysis requires hardware preflight mode")
        samples=[]
        checkpoint_index=0
        result=None
        deadline=time.monotonic()+READONLY_FEEDBACK_CHECKPOINTS[-1]+3.
        self.measured_state=None
        while time.monotonic()<deadline:
            self.check_cancel()
            self.ros.spin_once(self.node,timeout_sec=.05)
            if self.measured_state is None:
                continue
            received,msg=self.measured_state
            self.measured_state=None
            stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
            now=self.node.get_clock().now().nanoseconds*1e-9
            if time.monotonic()-received>1. or not 0<stamp or not -.1<=now-stamp<=1.:
                raise PlanRejected("Real preflight: stale or invalid joint-state timestamp")
            p,v=feedback_arrays(msg)
            assert_real_position_bounds(self.model,p,"Measured joint feedback")
            if getattr(self.args,"ready_position_only",False):
                assert_ready_position_margin(self.model,p)
            if samples and (stamp<=samples[-1][0] or stamp-samples[-1][0]>READONLY_FEEDBACK_MAX_GAP):
                raise PlanRejected("Real preflight: discontinuous joint-state timestamps")
            samples.append((stamp,p,v))
            if stamp-samples[0][0]>=READONLY_FEEDBACK_CHECKPOINTS[checkpoint_index]:
                result=readonly_feedback_checkpoint(
                    samples,expected,
                    final=checkpoint_index==len(READONLY_FEEDBACK_CHECKPOINTS)-1,
                    log=lambda message:print(message,flush=True))
                if result is not None:
                    break
                checkpoint_index+=1
        if result is None:
            raise PlanRejected("Real preflight: required continuous feedback window did not complete")
        print(f"[REAL FEEDBACK WINDOW] {result['sample_count']} samples, "
              f"{result['duration']:.3f}s; max position delta={result['max_delta']:.8f} rad; "
              f"max position span={result['max_span']:.8f} rad; "
              f"max absolute mean reported velocity={result['max_mean_velocity']:.8f} rad/s; "
              f"max instantaneous reported velocity={result['max_velocity']:.8f} rad/s.",flush=True)
        if result["velocity_unresolved"]:
            self.feedback_velocity_unresolved=True
            print("[REAL FEEDBACK WARNING] Position window bounded, but instantaneous velocity "
                  "exceeds the unchanged stationary threshold. Read-only planning only; "
                  "physical execution remains blocked.",flush=True)
        else:
            print("[REAL FEEDBACK] Position window and reported velocity within software thresholds; "
                  "no motion authorization.",flush=True)

    def verify_trajectory_controller(self):
        from controller_manager_msgs.srv import ListControllers
        from rcl_interfaces.srv import GetParameters
        real_preflight=getattr(self,"real_preflight",False)
        if real_preflight:
            def discovery_wait():
                self.check_cancel()
                self.ros.spin_once(self.node,timeout_sec=.1)
            detail=wait_for_real_robot_graph(self.node.get_node_names_and_namespaces,discovery_wait)
            print(f"[REAL GRAPH VERIFIED] {detail}",flush=True)
        controllers=self.call("/controller_manager/list_controllers",ListControllers.Request()).controller
        if not any(c.name=="left_joint_trajectory_controller" and c.state=="active"
                   and c.type=="joint_trajectory_controller/JointTrajectoryController" for c in controllers):
            raise PlanRejected("Expected active Robot 1 joint trajectory controller")
        req=GetParameters.Request()
        req.names=["interpolation_method"]
        vals=self.call("/left_joint_trajectory_controller/get_parameters",req).values
        if len(vals)!=1 or vals[0].string_value not in ("splines","spline"):
            raise PlanRejected("Controller must use validated spline interpolation")
        if not real_preflight and self.node.get_node_names_and_namespaces().count(("move_group","/"))!=1:
            raise PlanRejected("Expected exactly one global MoveIt instance")
        if real_preflight:
            from rcl_interfaces.msg import ParameterType as PT
            req.names=["open_loop_control","use_sim_time"]
            vals=self.call("/left_joint_trajectory_controller/get_parameters",req).values
            if len(vals)!=2 or any(v.type!=PT.PARAMETER_BOOL or v.bool_value for v in vals):
                raise PlanRejected("Real preflight requires closed-loop controller feedback and wall time")
            req.names=["use_sim_time"]
            vals=self.call("/move_group/get_parameters",req).values
            if len(vals)!=1 or vals[0].type!=PT.PARAMETER_BOOL or vals[0].bool_value:
                raise PlanRejected("Real preflight requires MoveIt wall time")
            # Ensure none of the required graph identities disappeared or became
            # ambiguous while the read-only controller parameters were queried.
            detail=wait_for_real_robot_graph(self.node.get_node_names_and_namespaces,discovery_wait)
            print(f"[REAL GRAPH RECHECKED] {detail}",flush=True)

    def parameters(self,names):
        from rcl_interfaces.srv import GetParameters
        req=GetParameters.Request()
        req.names=list(names)
        result=self.call("/move_group/get_parameters",req).values
        if len(result)!=len(names):
            raise PlanRejected("Incomplete live MoveIt parameters")
        return result

    def load_model(self,job):
        from rcl_interfaces.msg import ParameterType as PT
        self.parameter_names=[f"robot_description_planning.joint_limits.{j}.{k}"
                              for j in JOINTS for k in LIMIT_KEYS]
        values=self.parameters(["robot_description",*self.parameter_names])
        urdf,limits=robot_parameter_snapshot(self.parameter_names,values,PT)
        model=AxialIK(urdf,FRAME,TIP,JOINTS)
        if model_signature(model)!=job["model_signature"]:
            raise PlanRejected("Robot TCP chain changed since analysis")
        self.velocity,self.acceleration,self.jerk,inherited=resolve_joint_limits(
            model,values[1:],PT,self.args.velocity_scale,self.args.acceleration_scale)
        self.model=model
        self.limit_parameters=limits
        print(f"[JOINT LIMITS VERIFIED] URDF position bounds retained where MoveIt overrides "
              f"are unset ({len(inherited)}/{len(JOINTS)} joints). "
              f"Live velocity, acceleration and enabled jerk limits verified.",flush=True)
        self.robot_description=urdf

    def scene(self):
        from moveit_msgs.msg import PlanningSceneComponents as C
        from moveit_msgs.srv import GetPlanningScene
        req=GetPlanningScene.Request()
        req.components.components=(C.ROBOT_STATE|C.ROBOT_STATE_ATTACHED_OBJECTS|
            C.WORLD_OBJECT_GEOMETRY|C.ALLOWED_COLLISION_MATRIX|C.TRANSFORMS|C.OCTOMAP|
            C.LINK_PADDING_AND_SCALING)
        return self.call("/get_planning_scene",req).scene

    def scene_signature(self, scene):
        return scene_fingerprints(scene)

    def joint_state(self,scene):
        s=scene.robot_state.joint_state
        if len(s.name)!=len(s.position) or len(set(s.name))!=len(s.name):
            raise PlanRejected("Invalid live robot state")
        try:
            p=np.array([s.position[s.name.index(n)] for n in JOINTS])
        except ValueError as exc:
            raise PlanRejected("Live joint state incomplete") from exc
        if not np.isfinite(p).all():
            raise PlanRejected("Nonfinite live state")
        return p

    def verify_product_mesh(self,job):
        vertices,faces=expected_stl(self.args.product_stl, job)
        scene=self.scene()
        if any(o.id=="openarmx_fixed_x_painting_product" for o in scene.world.collision_objects):
            raise PlanRejected("Old embedded product collision object still present; restart the simulation")
        registered=[o for o in scene.world.collision_objects if o.id==MESH_ID]
        if (len(registered)!=1 or len(registered[0].meshes)!=1
                or len(registered[0].mesh_poses)!=1 or registered[0].primitives
                or registered[0].planes):
            raise PlanRejected("Product collision object missing in live planning scene")
        live=registered[0].meshes[0]
        if (len(live.vertices)!=len(vertices) or len(live.triangles)!=len(faces)):
            raise PlanRejected(f"Live product mesh counts differ: "
                               f"live {len(live.vertices)} vertices/{len(live.triangles)} triangles; "
                               f"selected STL {len(vertices)} vertices/{len(faces)} triangles")
        # MoveIt can return geometry in its planning frame rather than FRAME.
        # Compare the complete actual mesh in Robot 1 base coordinates.
        o=registered[0]
        def pose_matrix(p):
            t=np.eye(4)
            t[:3,:3]=Rotation.from_quat([p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w]).as_matrix()
            t[:3,3]=[p.position.x,p.position.y,p.position.z]
            return t
        tf=np.eye(4)
        if o.header.frame_id!=FRAME:
            from rclpy.time import Time
            deadline=time.monotonic()+5.
            while not self.tf.can_transform(FRAME,o.header.frame_id,Time()):
                self.check_cancel()
                if time.monotonic()>deadline:
                    raise PlanRejected("Product collision frame transform unavailable")
                self.ros.spin_once(self.node,timeout_sec=.05)
            value=self.tf.lookup_transform(FRAME,o.header.frame_id,Time()).transform
            tf[:3,:3]=Rotation.from_quat([value.rotation.x,value.rotation.y,value.rotation.z,value.rotation.w]).as_matrix()
            tf[:3,3]=[value.translation.x,value.translation.y,value.translation.z]
        if hasattr(o,"pose"):
            tf=tf@pose_matrix(o.pose)
        tf=tf@pose_matrix(o.mesh_poses[0])
        actual=np.array([[p.x,p.y,p.z] for p in live.vertices])@tf[:3,:3].T+tf[:3,3]
        actual_faces=np.array([list(f.vertex_indices) for f in live.triangles])
        matched,detail=compare_meshes(actual,actual_faces,vertices,faces)
        if not matched:
            print(f"[COLLISION POSE DIAGNOSTICS] {product_pose_diagnostics(job['robot_product_transform'],tf)}",flush=True)
            raise PlanRejected(f"Live product mesh pose or triangles differ: {detail}. "
                               "Confirm the Control Station product pose and STL CAD origin match the analysed plan.")
        # Never use a collision allow-list exemption for the product.
        acm=scene.allowed_collision_matrix
        if MESH_ID in acm.entry_names:
            i=acm.entry_names.index(MESH_ID)
            if any(acm.entry_values[i].enabled):
                raise PlanRejected("Product collision exemptions present")
        if any(acm.default_entry_values):
            raise PlanRejected("Default collision exemptions prevent strict product validation")
        print(f"[COLLISION VERIFIED] {self.args.product_stl}: {len(faces)} triangles at analysed Robot 1 pose.",flush=True)
        return scene

    def state_with(self,q):
        state=copy.deepcopy(self.base_state)
        state.is_diff=False
        for n,p in zip(JOINTS,q):
            state.joint_state.position[state.joint_state.name.index(n)]=float(p)
        return state

    def ensure_approach_planner(self):
        from moveit_msgs.srv import GetPlannerParams, SetPlannerParams
        def get():
            req=GetPlannerParams.Request()
            req.pipeline_id="ompl"
            req.group=GROUP
            req.planner_config=APPROACH_PLANNER
            return self.call("/get_planner_params",req).params
        if not approach_config_matches(get()):
            # Never write default/group planner parameters. Register just this
            # controller's named configuration in verified fake hardware.
            self.verify_simulation()
            req=SetPlannerParams.Request()
            req.pipeline_id="ompl"
            req.group=GROUP
            req.planner_config=APPROACH_PLANNER
            req.replace=True
            req.params.keys=list(APPROACH_CONFIG)
            req.params.values=list(APPROACH_CONFIG.values())
            self.call("/set_planner_params",req)
            if not approach_config_matches(get()):
                raise PlanRejected("Dedicated dense approach planner configuration was not accepted")
            print("[APPROACH PLANNER] Verified dedicated RRTConnect configuration; "
                  "longest_valid_segment_fraction=0.0001; default planner unchanged.",flush=True)

    def approach(self,start,target):
        from moveit_msgs.msg import Constraints,JointConstraint
        from moveit_msgs.srv import GetMotionPlan
        real_preflight=getattr(self,"real_preflight",False)
        if not real_preflight:
            self.ensure_approach_planner()
        req=GetMotionPlan.Request()
        m=req.motion_plan_request
        m.pipeline_id="ompl"
        m.planner_id="" if real_preflight else APPROACH_PLANNER
        m.group_name=GROUP
        m.start_state=self.state_with(start)
        m.num_planning_attempts=1
        m.allowed_planning_time=15.
        m.max_velocity_scaling_factor=self.args.velocity_scale
        m.max_acceleration_scaling_factor=self.args.acceleration_scale
        m.goal_constraints=[Constraints(joint_constraints=[
            JointConstraint(joint_name=n,position=float(p),tolerance_above=.0001,
                           tolerance_below=.0001,weight=1.) for n,p in zip(JOINTS,target)])]
        res=self.call("/plan_kinematic_path",req,25.).motion_plan_response
        if res.error_code.val!=1:
            from moveit_msgs.msg import MoveItErrorCodes
            code=res.error_code.val
            names=[n for n in dir(MoveItErrorCodes) if n.isupper()
                   and getattr(MoveItErrorCodes,n,None)==code]
            print(f"[APPROACH] MoveIt rejected joint plan: {code} "
                  f"({', '.join(names) or 'unknown error'}).",flush=True)
            return None
        jt=res.trajectory.joint_trajectory
        names=list(jt.joint_names)
        if (len(names)!=len(set(names)) or not set(JOINTS)<=set(names)
                or not jt.points or any(len(p.positions)!=len(names) for p in jt.points)):
            print("[APPROACH] MoveIt returned an empty or malformed joint trajectory.",flush=True)
            return None
        idx=[names.index(n) for n in JOINTS]
        q=[start]+[[point.positions[i] for i in idx] for point in jt.points]
        if not np.isfinite(q).all() or not same(q[-1],target):
            print(f"[APPROACH] MoveIt endpoint mismatch: "
                  f"{np.max(np.abs(np.asarray(q[-1])-target)):.6f} rad.",flush=True)
            return None
        # Close tiny joint-target tolerance explicitly, then validate that bridge.
        points=compress_collinear_edges([*q,target])
        print(f"[APPROACH PLANNER] Dense planner returned {len(q)+1} points; "
              f"{len(points)} after removing redundant straight-edge samples.",flush=True)
        return points

    def validity(self,q,label,*,candidate=False):
        from moveit_msgs.srv import GetStateValidity
        self.check_cancel()
        req=GetStateValidity.Request()
        req.group_name=GROUP
        req.robot_state=self.state_with(q)
        response=self.call("/check_state_validity",req)
        if not response.valid:
            contacts=sorted({f"{c.contact_body_1} ↔ {c.contact_body_2}"
                             for c in response.contacts})
            detail="; ".join(contacts[:8]) or "no contact details returned"
            error=ApproachCandidateRejected if candidate else PlanRejected
            raise error(f"{label}: collision or invalid joint state ({detail}); "
                        f"joints={np.round(q,6).tolist()}")

    def optimized_intergroup(self,start,target):
        return optimize_group_transfer(start,target,self.approach,
                    lambda points,poses:self.prepare(points,poses,fast_intergroup=True),
                    self.velocity,log=lambda msg:print(msg,flush=True))

    def prepare(self,points,poses,*,fast_intergroup=False):
        def check(plan):
            samples=list(validation_samples(plan))
            if poses is not None:
                validate_paint_geometry(plan,self.model,poses,samples)
            for t,q in samples:
                self.check_cancel()
                key=np.asarray(q,dtype=np.float64).tobytes()
                if key not in self.checked:
                    self.validity(q,f"{'Painting' if poses is not None else 'Transfer'} sample at {t:.4f}s",
                                  candidate=poses is None)
                    self.checked.add(key)
            print(f"[PREFLIGHT] {'PAINT' if poses is not None else 'TRANSFER'}: "
                  f"{plan['duration']:.3f}s, {len(samples)} collision samples"
                  + (f", cruise {plan['cruise_speed']*1000:.1f} mm/s, "
                     f"{plan.get('speed_profile','SYMMETRIC_COSINE')}, "
                     f"ramps {plan['ramp']:.3f}/{plan.get('ramp_end',plan['ramp']):.3f}s"
                     if poses is not None else ""),flush=True)
        if poses is None:
            if fast_intergroup and len(clean_positions(points))==2:
                try:
                    direct=retime_transfer_scurve(points,self.model,self.velocity,self.acceleration,jerk=self.jerk)
                except PlanRejected as exc:
                    print(f"[INTERGROUP OPT] S-curve numerical certification failed: {exc}; using original retimer.",flush=True)
                else:
                    # Any actual collision invalidates the direct geometry.
                    # Do not retry the same line with a different timing.
                    check(direct)
                    return direct
            try:
                return checked_transfer(points,self.model,self.velocity,self.acceleration,
                    jerk=self.jerk,check=check,smooth_corners=True,
                    log=lambda msg:print(f"[APPROACH] {msg}",flush=True))
            except TransferPathRejected as exc:
                raise ApproachCandidateRejected(str(exc)) from exc
        plan=retime(points,self.model,self.velocity,self.acceleration,paint_speed=self.speed,jerk=self.jerk)
        if plan is not None:
            check(plan)
        return plan

    def recheck(self, expected):
        if getattr(self,"real_preflight",False):
            self.verify_real_preflight()
            self.verify_measured_stationary(expected)
        else:
            self.verify_simulation()
        scene=self.scene()
        assert_scene_unchanged(self.initial_scene_signature,self.scene_signature(scene),
                               "since preflight")
        scene_q=self.joint_state(scene)
        if getattr(self,"real_preflight",False):
            assert_real_position_bounds(self.model,scene_q,"Rechecked planning-scene state")
            if getattr(self.args,"ready_position_only",False):
                assert_ready_position_margin(self.model,scene_q)
        if not same(scene_q,expected):
            raise PlanRejected("Measured joint state differs from preflight start")
        from rcl_interfaces.msg import ParameterType as PT
        values=self.parameters(["robot_description",*self.parameter_names])
        urdf,limits=robot_parameter_snapshot(self.parameter_names,values,PT)
        assert_robot_parameters_unchanged(self.robot_description,self.limit_parameters,urdf,limits)
        print("[LIVE MODEL VERIFIED] Robot description and all typed joint-limit values unchanged.",flush=True)

    def execute(self,plan):
        if getattr(self,"real_preflight",False):
            raise PlanRejected("Hardware preflight cannot execute motion")
        from moveit_msgs.msg import RobotTrajectory
        from moveit_msgs.action import ExecuteTrajectory
        from trajectory_msgs.msg import JointTrajectoryPoint
        from action_msgs.msg import GoalStatus
        trajectory=RobotTrajectory()
        trajectory.joint_trajectory.joint_names=JOINTS
        for t,p,v,a in zip(plan["times"],plan["positions"],plan["velocities"],plan["accelerations"]):
            point=JointTrajectoryPoint(positions=p.tolist(),velocities=v.tolist(),accelerations=a.tolist())
            point.time_from_start.sec,point.time_from_start.nanosec=divmod(round(t*1e9),10**9)
            trajectory.joint_trajectory.points.append(point)
        if not self.executor.wait_for_server(timeout_sec=5.):
            raise PlanRejected("MoveIt execution action unavailable")
        self.monitor.publish(trajectory)
        goal=ExecuteTrajectory.Goal(trajectory=trajectory)
        future=self.executor.send_goal_async(goal)
        # Do not abandon a pending action request on cancellation: obtain its
        # handle first, then cancel the accepted goal.
        deadline=time.monotonic()+10.
        while not future.done():
            if time.monotonic()>deadline:
                raise PlanRejected("Execution goal acknowledgement timed out")
            self.ros.spin_once(self.node,timeout_sec=.05)
        self.active=future.result()
        if self.active is None or not self.active.accepted:
            raise PlanRejected("Execution goal rejected")
        result=self.active.get_result_async()
        deadline=time.monotonic()+plan["duration"]+15.
        next_scene_check=time.monotonic()+.5
        while not result.done():
            self.check_cancel()
            if time.monotonic()>deadline:
                raise PlanRejected("Execution timed out")
            self.ros.spin_once(self.node,timeout_sec=.05)
            if time.monotonic()>=next_scene_check:
                assert_scene_unchanged(self.initial_scene_signature,self.scene_signature(self.scene()),
                                       "during simulated execution")
                next_scene_check=time.monotonic()+.5
        response=result.result()
        self.active=None
        if response.status!=GoalStatus.STATUS_SUCCEEDED or response.result.error_code.val!=1:
            raise PlanRejected("MoveIt execution failed")
        self.recheck(plan["positions"][-1])

    def run(self,job):
        real_preflight=getattr(self,"real_preflight",False)
        if real_preflight:
            self.verify_real_preflight()
        else:
            self.verify_simulation()
            print("[SIMULATION VERIFIED] Active fake hardware and spline controller.",flush=True)
        self.load_model(job)
        scene=self.verify_product_mesh(job)
        self.base_state=scene.robot_state
        self.initial_scene_signature=self.scene_signature(scene)
        self.speed=float(job["painting_speed_mm_s"])/1000.
        self.checked=set()
        start=self.joint_state(scene)
        if getattr(self.args,"ready_position_only",False):
            if not real_preflight:
                raise PlanRejected("Ready-position check requires read-only real preflight")
            margin=assert_ready_position_margin(self.model,start)
            self.verify_measured_stationary(start)
            self.validity(start,"Measured ready-position state")
            self.recheck(start)
            print(f"[READY POSITION] Measured pose in radians: {dict(zip(JOINTS,map(float,start)))}; "
                  f"minimum initial joint-limit margin={margin:.6f} rad.",flush=True)
            if getattr(self,"feedback_velocity_unresolved",False):
                print("[READY POSITION GEOMETRY PASSED — VELOCITY FEEDBACK UNRESOLVED] "
                      "No motion or spray commands issued. Hardware execution remains blocked.",flush=True)
            else:
                print("[READY POSITION CHECK PASSED] Current pose and feedback passed read-only checks. "
                      "No motion authorization; full trajectory preflight still required.",flush=True)
            return
        first_target=clean_positions(job["sections"][0]["segments"][-1]["positions"])[0]
        if real_preflight:
            assert_real_position_bounds(self.model,start,"Initial planning-scene state")
            assert_real_position_bounds(self.model,first_target,"First painting joint state")
            self.verify_measured_stationary(start)
        self.validity(start,"Current robot state" if real_preflight else "Current simulation robot state")
        self.validity(first_target,"First painting joint state")
        print("[APPROACH] Current state and first painting joint state are collision-valid.",flush=True)
        queue=make_queue(job,start,self.approach,self.prepare,intergroup_optimizer=self.optimized_intergroup)
        self.recheck(start)
        self.emit("JOB_PREFLIGHT_COMPLETED",f"{len(job['sections'])} groups; {len(queue)} segments; no motion issued")
        if real_preflight:
            if getattr(self,"feedback_velocity_unresolved",False):
                print("[REAL PLAN PREFLIGHT PASSED — VELOCITY FEEDBACK UNRESOLVED] "
                      "No motion or spray commands issued; physical execution remains blocked.",flush=True)
            else:
                print("[REAL PREFLIGHT PASSED] No motion or spray commands issued. Not a hardware execution authorization.",flush=True)
            return
        if not self.args.execute_simulation:
            return
        self.emit("RECORD_START","Starting validated simulation recording")
        first=True
        for kind,gid,plan in queue:
            self.recheck(plan["positions"][0])
            if kind=="paint":
                if first:
                    self.emit("PAINTING_START","Starting validated simulation painting")
                    first=False
                self.emit("GROUP_START",f"Group {gid}",{"group_id":gid})
            self.execute(plan)
            if kind=="paint":
                self.emit("GROUP_END",f"Group {gid} completed",{"group_id":gid})
        self.emit("RECORD_STOP","Simulation recording completed")
        self.emit("PROGRAM_END","CSV TCP PATH COMPLETED")

    def close(self):
        if self.active is not None:
            future=self.active.cancel_goal_async()
            self.ros.spin_until_future_complete(self.node,future,timeout_sec=5.)
        self.node.destroy_node()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv",required=True)
    parser.add_argument("--product-stl",required=True,help="Same millimetre STL loaded in Control Station")
    parser.add_argument("--velocity-scale",type=float,required=True)
    parser.add_argument("--acceleration-scale",type=float,required=True)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--execute-simulation",action="store_true",help="Execute only after full live preflight and fake hardware verification")
    modes.add_argument("--preflight-real",action="store_true",help="Read-only hardware preflight; no execution or spray commands")
    parser.add_argument("--ready-position-only",action="store_true",
                        help="Check the current operator-established pose; no approach planning or motion")
    parser.add_argument("--expected-hardware-plugin",help="Exact Robot 1 hardware plugin reported by ros2 control list_hardware_components")
    parser.add_argument("--stationary-world-x",type=float,required=True,
                        help="Operator-confirmed stationary product World X (m)")
    args=parser.parse_args()
    if args.ready_position_only and not args.preflight_real:
        parser.error("--ready-position-only requires --preflight-real")
    if args.preflight_real!=bool(args.expected_hardware_plugin):
        parser.error("--preflight-real and --expected-hardware-plugin are required together")
    if not 0<args.velocity_scale<=1 or not 0<args.acceleration_scale<=1:
        parser.error("Motion scales must be in (0, 1]")
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    runtime=None
    try:
        job=load_job(args.csv)
        if not math.isfinite(args.stationary_world_x) or abs(args.stationary_world_x-float(job["world_x_m"]))>1e-6:
            raise PlanRejected("Stationary product X must match exported plan")
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        runtime=Runtime(args)
        def stop(*_):
            runtime.cancel=True
        signal.signal(signal.SIGINT,stop)
        signal.signal(signal.SIGTERM,stop)
        runtime.run(job)
        return 0
    except (ValueError,RuntimeError,OSError,KeyError,TypeError,IndexError) as exc:
        if runtime is not None:
            runtime.emit("ROBOT_STOP",str(exc))
        else:
            print(f"[PREFLIGHT FAILED] {exc}",file=sys.stderr)
        return 2
    finally:
        if runtime is not None:
            runtime.close()
        if rclpy.ok():
            rclpy.shutdown()


if __name__=="__main__":
    sys.exit(main())
