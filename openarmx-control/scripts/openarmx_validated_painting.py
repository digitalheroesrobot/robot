#!/usr/bin/env python3
"""Robot 1 fixed-X controller: simulation, read-only preflight, or supervised physical motion.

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
import select
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"reachability"))
from Axial_IK import AxialIK
from Painting_Plan import model_signature
from Painting_Limits import LIMIT_KEYS, resolve_joint_limits
from Painting_Timing import (PlanRejected, TransferPathRejected, clean_positions, retime,
                             validation_samples, validate_paint_geometry, checked_transfer, retime_transfer_scurve,
                             validate_bounds, retime_paint, paint_timing_summary, bore_surface_distance)
from Painting_Leads import short_surface_stroke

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
# Commissioning screens, NOT safety-rated speed or separation limits.
MAX_EXPORTED_PAINT_SPEED_MM_S=300.  # Robot 1 approved nominal painting-speed policy.
DRY_RUN_MAX_SPEED_FACTOR=0.1
DRY_RUN_MAX_JOINT_VELOCITY=0.25  # rad/s
DRY_RUN_MAX_JOINT_ACCELERATION=0.5  # rad/s²
DRY_RUN_TRACK_TOL=START_TOL
DRY_RUN_FEEDBACK_TIMEOUT=0.25
REAL_MOTION_CONFIRMATION="CONFIRM ALL GROUPS MOTION ONLY"
DRY_RUN_CONFIRMATION="CONFIRM ONE GROUP DRY RUN"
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

def require_physical_painting_speed(job):
    """Check the exported nominal speed, not the commissioning execution speed."""
    speed=job["painting_speed_mm_s"]
    values=[speed]+[section.get("painting_speed_mm_s",speed) for section in job["sections"]]
    if any(isinstance(value,bool) or not isinstance(value,(int,float))
           or not math.isfinite(value) or not 0<value<=MAX_EXPORTED_PAINT_SPEED_MM_S
           for value in values):
        raise PlanRejected(f"Physical motion requires exported painting speeds no greater than {MAX_EXPORTED_PAINT_SPEED_MM_S:g} mm/s")


def require_one_dry_run_group(job):
    if len(job["sections"])!=1:
        raise PlanRejected("Real dry run requires exactly one exported, validated painting group")
    require_physical_painting_speed(job)
    return job["sections"][0]


def dry_run_plan(plan, model, velocity, acceleration, jerk, *, speed_factor=DRY_RUN_MAX_SPEED_FACTOR):
    """Uniform integer time dilation preserves every controller spline coefficient.

    Rebuild from the exact nanosecond timestamps and derivatives sent to the
    controller; repeat the position and dynamic bound certification. A dry run
    never edits the exported CSV, poses or requested production painting speed.
    """
    from scipy.interpolate import BPoly
    velocity=np.minimum(np.asarray(velocity),DRY_RUN_MAX_JOINT_VELOCITY)
    acceleration=np.minimum(np.asarray(acceleration),DRY_RUN_MAX_JOINT_ACCELERATION)
    # Use an integer dilation so rounding the original nanosecond knots
    # cannot cut corners or alter their relative timing.
    if not 0.<speed_factor<=DRY_RUN_MAX_SPEED_FACTOR:
        raise PlanRejected("Physical motion speed factor exceeds commissioning ceiling")
    factor=max(math.ceil(1./speed_factor),
               math.ceil(float(np.max(np.abs(plan["spline"].derivative(1).c)/velocity))),
               math.ceil(math.sqrt(float(np.max(np.abs(plan["spline"].derivative(2).c)/acceleration)))))
    ns=np.rint(np.asarray(plan["times"])*1e9).astype(np.int64)
    if (ns[0]!=0 or np.any(np.diff(ns)<=0) or factor>10000
            or not np.allclose(np.asarray(plan["times"]),ns/1e9,atol=1e-11,rtol=0)):
        raise PlanRejected("Real dry run: invalid or excessive certified time dilation")
    scaled=dict(plan)
    scaled["times"]=ns*factor/1e9
    scaled["velocities"]=np.asarray(plan["velocities"])/factor
    scaled["accelerations"]=np.asarray(plan["accelerations"])/factor**2
    scaled["duration"]=float(scaled["times"][-1])
    for key in ("ramp","ramp_end"):
        if key in scaled:
            scaled[key]*=factor
    if "paint_window" in scaled:
        scaled["paint_window"]=tuple(t*factor for t in scaled["paint_window"])
    for key in ("cruise_speed","target_speed","min_cruise_speed","max_cruise_speed"):
        if key in scaled:
            scaled[key]/=factor
    scaled["spline"]=BPoly.from_derivatives(scaled["times"],np.stack((
        scaled["positions"],scaled["velocities"],scaled["accelerations"]),axis=1))
    # Leave a tracking-error allowance inside the existing position limits.
    # This is a stricter software screen, not a physical clearance guarantee.
    validate_bounds(scaled["spline"],np.asarray(model.lower)+2*DRY_RUN_TRACK_TOL,
                    np.asarray(model.upper)-2*DRY_RUN_TRACK_TOL,velocity,acceleration,jerk,
                    subdivide_derivatives=True)
    scaled["dry_run_factor"]=factor
    return scaled


def dry_run_controller_tolerances(values, PT):
    """Use stricter of the live JTC constraints and commissioning caps."""
    if len(values)!=2*len(JOINTS)+2:
        raise PlanRejected("Real dry run: incomplete controller tolerances")
    numbers=[]
    for v in values:
        if v.type==PT.PARAMETER_DOUBLE:
            n=float(v.double_value)
        elif v.type==PT.PARAMETER_INTEGER:
            n=float(v.integer_value)
        else:
            raise PlanRejected("Real dry run: missing controller tolerance")
        if not math.isfinite(n) or n<0.:
            raise PlanRejected("Real dry run: invalid controller tolerance")
        numbers.append(n)
    def tighter(v,cap):
        return min(v,cap) if v>0. else cap
    return ([tighter(v,DRY_RUN_TRACK_TOL) for v in numbers[:7]],
            [tighter(v,DRY_RUN_TRACK_TOL) for v in numbers[7:14]],
            tighter(numbers[14],STATIONARY_VELOCITY_TOL),tighter(numbers[15],1.))


def check_dry_run_tracking(feedback, plan, model, velocity, *, scheduled_start=None, now=None):
    names=list(feedback.joint_names)
    if len(names)!=len(JOINTS) or set(names)!=set(JOINTS):
        raise PlanRejected("Real dry run: missing or ambiguous controller feedback joints")
    idx=[names.index(j) for j in JOINTS]
    def values(point,field):
        q=np.asarray(getattr(point,field),dtype=float)
        if q.shape!=(len(JOINTS),) or not np.isfinite(q).all():
            raise PlanRejected("Real dry run: incomplete or invalid controller tracking feedback")
        return q[idx]
    actual=values(feedback.actual,"positions")
    desired=values(feedback.desired,"positions")
    measured_v=values(feedback.actual,"velocities")
    if scheduled_start is None:
        t=feedback.desired.time_from_start.sec+feedback.desired.time_from_start.nanosec*1e-9
    else:
        # Older Humble JTC releases leave desired.time_from_start at zero.
        # Use a scheduled goal timestamp and the stamped feedback header.
        stamp=feedback.header.stamp.sec+feedback.header.stamp.nanosec*1e-9
        if now is None or not 0<stamp or not -.1<=now-stamp<=DRY_RUN_FEEDBACK_TIMEOUT:
            raise PlanRejected("Real dry run: controller feedback timestamp missing or stale")
        t=max(0.,stamp-scheduled_start)
    if not 0<=t<=plan["duration"]+1.:
        raise PlanRejected("Real dry run: invalid controller trajectory timestamp")
    expected=plan["spline"](min(t,plan["duration"]))
    assert_real_position_bounds(model,actual,"Controller tracking feedback")
    for source,errors in (("actual-desired",np.abs(actual-desired)),
                          ("desired-certified",np.abs(desired-expected)),
                          ("actual-certified",np.abs(actual-expected))):
        i=int(np.argmax(errors))
        if errors[i]>DRY_RUN_TRACK_TOL:
            raise PlanRejected("Real dry run: measured/controller desired path exceeds tracking tolerance "
                               f"({source}); {JOINTS[i]}; error={errors[i]:.9f} rad; "
                               f"limit={DRY_RUN_TRACK_TOL:.9f} rad; trajectory_t={t:.6f}s")
    if np.any(np.abs(measured_v)>np.minimum(velocity,DRY_RUN_MAX_JOINT_VELOCITY)):
        raise PlanRejected("Real dry run: measured joint velocity exceeds commissioning ceiling")
    return actual,t


def real_action_result_details(response, *, succeeded_status, successful_code):
    """Report the actual ROS action outcome, independently of feedback coverage."""
    status=getattr(response,"status",None)
    payload=getattr(response,"result",None)
    code=getattr(payload,"error_code",None)
    error=str(getattr(payload,"error_string",""))
    detail=f"status={status!r}; error_code={code!r}; error_string={error!r}"
    if response is None or payload is None:
        raise PlanRejected(f"Physical motion: missing controller action result; {detail}")
    if status!=succeeded_status or code!=successful_code:
        raise PlanRejected(f"Physical motion: unsuccessful controller action; {detail}")
    return detail


def physical_tracking_completion_issue(tracking,last_t,duration,now):
    """Never treat a successful action status alone as proof of tracked motion."""
    if tracking is None:
        return "no validated controller tracking feedback"
    age=now-tracking[0]
    if not math.isfinite(age) or not 0.<=age<=DRY_RUN_FEEDBACK_TIMEOUT:
        return f"stale controller tracking feedback: age={age:.6f}s (limit {DRY_RUN_FEEDBACK_TIMEOUT:.3f}s)"
    if not math.isfinite(last_t) or last_t<duration-DRY_RUN_FEEDBACK_TIMEOUT:
        return (f"incomplete controller tracking feedback: last_t={last_t:.6f}s; "
                f"planned_duration={duration:.6f}s; "
                f"required_at_least={duration-DRY_RUN_FEEDBACK_TIMEOUT:.6f}s")
    return None


def finish_physical_tracking(get_tracking, get_feedback_error, *, duration,
                             spin_once, check_cancel, clock=time.monotonic):
    """Allow an already successful terminal result to race its queued feedback.

    No further goal is sent. Retain the same timestamp, coverage and freshness
    requirements; do not wait for stale feedback or forgive a feedback error.
    """
    deadline=clock()+DRY_RUN_FEEDBACK_TIMEOUT
    while True:
        check_cancel()
        error=get_feedback_error()
        if error is not None:
            raise PlanRejected(str(error))
        tracking,last_t=get_tracking()
        now=clock()
        issue=physical_tracking_completion_issue(tracking,last_t,duration,now)
        if issue is None and now<=deadline:
            return
        if issue is None:
            raise PlanRejected("Physical motion: terminal feedback arrived after the bounded completion wait")
        if tracking is not None and not 0.<=now-tracking[0]<=DRY_RUN_FEEDBACK_TIMEOUT:
            raise PlanRejected(f"Physical motion: {issue}")
        if now>=deadline:
            raise PlanRejected(f"Physical motion: {issue}")
        spin_once(min(.02,deadline-now))



def painting_passes(section):
    """Verify exact repeated copies and return their original pass geometry.

    Keep this integrity check separate from execution grouping: a circle
    may only be joined after the repeat seam has passed live preflight.
    Open reversals still require rest-to-rest timing at the shared endpoint.
    """
    reset="repeat_reset" in section
    reversal="repeat_reversal" in section
    if not reset and not reversal:
        return [section]
    if reset and reversal:
        raise PlanRejected("Conflicting repeated-path metadata")
    meta=section["repeat_reset" if reset else "repeat_reversal"]
    if not isinstance(meta,dict) or set(meta)!={"count","pose_points","joint_points"}:
        raise PlanRejected("Invalid repeated-path metadata")
    count,pn,qn=(meta[k] for k in ("count","pose_points","joint_points"))
    if (any(type(x) is not int for x in (count,pn,qn)) or not 2<=count<=99 or min(pn,qn)<2):
        raise PlanRejected("Invalid repeated-path counts")
    poses=np.asarray(section["poses"],dtype=float)
    q=np.asarray(section["segments"][-1]["positions"],dtype=float)
    overlap=0 if reset else 1
    if (poses.shape!=(overlap+count*(pn-overlap),7) or q.shape!=(overlap+count*(qn-overlap),7)
            or not np.isfinite(poses).all() or not np.isfinite(q).all()):
        raise PlanRejected("Repeated-path waypoint count mismatch")
    passes=[]
    for i in range(count):
        p=poses[i*(pn-overlap):i*(pn-overlap)+pn]
        points=q[i*(qn-overlap):i*(qn-overlap)+qn]
        step=-1 if reversal and i%2 else 1
        if (not np.array_equal(p,poses[:pn][::step])
                or not np.array_equal(points,q[:qn][::step])):
            raise PlanRejected("Repeated-path copy differs from analysed geometry")
        passes.append({**section,"poses":p.tolist(),
                       "segments":[{"kind":"paint","positions":points.tolist()}]})
    return passes

def repair_overlapping_circle(section, passes, model):
    """Simulation candidate for a tiny overlapping seam, not a new IK search.

    Only overlapping endpoint knots and, if needed, a few immediately
    adjacent near-limit knots at internal junctions change. All other
    source poses and joint knots, including the group entry/exit, remain exact. Full pose/dynamic/collision checks on the revised path are
    mandatory; the exported files are never rewritten.
    """
    label=f"Group {section['group_id']}: local circular seam repair"
    if section.get("internal_bore",False):
        raise PlanRejected(f"{label}: bore surface constraints require source-aware certification")
    poses=np.asarray(passes[0]["poses"],float)
    q=clean_positions(passes[0]["segments"][-1]["positions"])
    if len(poses)<4 or len(q)!=len(poses):
        raise PlanRejected(f"{label}: cannot match exact analysed endpoint knots")
    xyz=poses[:,:3]
    rotations=Rotation.from_quat(poses[:,3:])
    lengths=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    gap=float(np.linalg.norm(xyz[-1]-xyz[0]))
    if (np.any(lengths<1e-8) or gap>.0005 or gap>.2*float(np.median(lengths))):
        raise PlanRejected(f"{label}: endpoints do not overlap within the existing 0.5 mm corridor")
    # Refuse branch changes even when the Cartesian endpoints are close.
    joint_gap=float(np.max(np.abs(q[0]-q[-1])))
    adjacent=max(float(np.max(np.abs(q[1]-q[0]))),float(np.max(np.abs(q[-1]-q[-2]))))
    if joint_gap>1.5*adjacent+1e-10:
        raise PlanRejected(f"{label}: endpoint IK branch change")
    # Verify one-to-one correspondence with the live model, not index guesses.
    for pose,rotation,point in zip(poses,rotations,q):
        x,r,_,_=model.fk(point)
        if np.linalg.norm(x-pose[:3])>.0005 or (rotation.inv()*Rotation.from_matrix(r)).magnitude()>math.radians(.5):
            raise PlanRejected(f"{label}: original endpoint/source joint correspondence failed")
    knot=(q[0]+q[-1])*.5
    def assembled(knot):
        return np.vstack([q[:-1],*[block for i in range(1,len(passes))
            for block in (knot[None,:],q[1:] if i==len(passes)-1 else q[1:-1])]])
    joints_out=assembled(knot)
    seams=[i*(len(q)-1) for i in range(1,len(passes))]
    # A midpoint may create spline overshoot when joints lie at their limits.
    # Propose a small interior seed locally, never clip a commanded spline.
    # The production retimer still certifies the whole candidate afterwards.
    from scipy.interpolate import CubicSpline, BPoly
    xyz_out=np.asarray([model.fk(point)[0] for point in joints_out])
    steps=np.linalg.norm(np.diff(xyz_out,axis=0),axis=1)
    if np.any(steps<1e-8):
        raise PlanRejected(f"{label}: degenerate merged TCP edge")
    path=CubicSpline(np.r_[0.,np.cumsum(steps)],joints_out,axis=0,bc_type="natural")
    hull=BPoly.from_power_basis(path).c
    if np.any(hull<model.lower-1e-9) or np.any(hull>model.upper+1e-9):
        from scipy.optimize import least_squares
        margin=.0008
        lo=model.lower+margin
        hi=model.upper-margin
        if np.any(lo>=hi):
            raise PlanRejected(f"{label}: insufficient joint range for local seed")
        target,rotation,_,_=model.fk(knot)
        rotation=Rotation.from_matrix(rotation)
        tangent_seed=(q[-2]+q[1])*.5
        def residual(point):
            x,r,_,_=model.fk(point)
            return np.r_[x-target,.05*(rotation.inv()*Rotation.from_matrix(r)).as_rotvec(),
                         .05*(point-tangent_seed)]
        local=least_squares(residual,np.clip(knot,lo,hi),bounds=(lo,hi),max_nfev=60)
        knot=local.x
        joints_out=assembled(knot)
        for seam_index in seams:
            for idx in range(seam_index-2,seam_index+4):
                if 0<idx<len(joints_out)-1:
                    joints_out[idx]=np.clip(joints_out[idx],lo,hi)
        print(f"[LOCAL SEAM] Group {section['group_id']}: testing limit-aware local joint seeds.",flush=True)
    if np.any(joints_out<model.lower) or np.any(joints_out>model.upper):
        raise PlanRejected(f"{label}: proposed joint knots outside limits")
    # Validate every changed reference against its original selected pose.
    # Only the explicitly merged endpoint pair may change roll up to 1 degree.
    # All neighbouring poses keep the original full 0.5-degree tolerance.
    source_poses=np.vstack([poses[:-1],*[block for i in range(1,len(passes))
        for block in (poses[0:1],poses[1:] if i==len(passes)-1 else poses[1:-1])]])
    original_joints=assembled((q[0]+q[-1])*.5)
    poses_out=source_poses.copy()
    max_position=max_axis=max_angle=0.
    seam_set=set(seams)
    for idx,point in enumerate(joints_out):
        if idx not in seam_set and np.array_equal(point,original_joints[idx]):
            continue
        x,r,_,_=model.fk(point)
        r=Rotation.from_matrix(r)
        sources=poses[[0,-1]] if idx in seam_set else source_poses[idx:idx+1]
        source_rotations=Rotation.from_quat(sources[:,3:])
        position_errors=np.linalg.norm(sources[:,:3]-x,axis=1)
        axis_errors=np.arccos(np.clip(source_rotations.as_matrix()[:,:,2]@r.as_matrix()[:,2],-1.,1.))
        relative=(source_rotations.inv()*r).magnitude()
        max_position=max(max_position,float(np.max(position_errors)))
        max_axis=max(max_axis,float(np.max(axis_errors)))
        max_angle=max(max_angle,float(np.max(relative)))
        if (np.max(position_errors)>.0005 or np.max(axis_errors)>math.radians(.5)
                or np.max(relative)>math.radians(1. if idx in seam_set else .5)):
            raise PlanRejected(f"{label}: local position, spray-axis or roll adjustment exceeds bounds")
        poses_out[idx]=np.r_[x,r.as_quat()]
    for idx in seams:
        if ((poses_out[idx,:3]-poses_out[idx-1,:3])@(xyz[-1]-xyz[-2])<=0. or
                (poses_out[idx+1,:3]-poses_out[idx,:3])@(xyz[1]-xyz[0])<=0.):
            raise PlanRejected(f"{label}: merged seam would reverse painting direction")
    repaired={**section,"poses":poses_out.tolist(),
              "segments":[{"kind":"paint","positions":joints_out.tolist()}]}
    print(f"[LOCAL SEAM] Group {section['group_id']}: merged {len(passes)-1} overlapping junctions; "
          f"max pose shift={max_position*1000:.3f} mm, "
          f"spray axis={np.degrees(max_axis):.3f} deg, "
          f"tool orientation={np.degrees(max_angle):.3f} deg; pending full simulation preflight.",flush=True)
    return [repaired]


def execution_painting_passes(section, *, seam_model=None):
    """One continuous candidate for circular repeats, not a return transfer.

    Preserve the original export; only simulation may repair a tiny overlap.
    A short, forward closure
    edge may be retimed with the complete group, using the same live corridor,
    speed, joint-limit and collision certification as all other paint edges.
    Never turn a coincident-pose/different-IK seam into a spray-on joint jump.
    The repeated-copy integrity checks apply even to existing schema 2/3 files.
    """
    passes=painting_passes(section)
    if "repeat_reset" not in section:
        return passes
    poses=np.asarray(passes[0]["poses"],dtype=float)
    xyz=poses[:,:3]
    edges=np.diff(xyz,axis=0)
    lengths=np.linalg.norm(edges,axis=1)
    seam=xyz[0]-xyz[-1]
    gap=float(np.linalg.norm(seam))
    label=f"Group {section['group_id']}: continuous circular repeat seam"
    # A very small overlap is not a new spray segment. Repair it locally
    # only in simulation, where the complete revised spline is checked.
    if gap<=.0005 and (gap<1e-8
            or float(seam@edges[-1])<=0. or float(seam@edges[0])<=0.):
        if seam_model is not None:
            return repair_overlapping_circle(section,passes,seam_model)
        # Preserve the physical-mode rejection, including older callers
        # without a live-model simulation repair context.
    if gap<1e-8:
        raise PlanRejected(f"{label}: coincident TCP endpoints with different pose or joint state; "
                           "cannot continuously coat on the exact exported IK path; "
                           "overlap repair requires simulation and source-aware certification before physical use")
    if (len(poses)<4 or np.any(lengths<1e-8)
            or gap>1.5*float(np.median(lengths)) or gap>.10*float(np.sum(lengths))
            or float(seam@edges[-1])<=0. or float(seam@edges[0])<=0.):
        raise PlanRejected(f"{label}: closure is not a short forward continuation of the sampled circle; "
                           "overlap repair is simulation-only")
    rotations=Rotation.from_quat(poses[:,3:])
    angle=(rotations[-1].inv()*rotations[0]).magnitude()
    adjacent=(rotations[:-1].inv()*rotations[1:]).magnitude()
    if angle>1.5*max(float(adjacent[0]),float(adjacent[-1]))+1e-8:
        raise PlanRejected(f"{label}: abrupt tool orientation change")
    # Do not actually certify or bypass anything here. Runtime.prepare
    # validates the entire assembled spline (including the new closure).
    return [section]


def load_job(csv_path):
    csv_path=Path(csv_path)
    data=json.loads(Path(str(csv_path)+".plan.json").read_text(encoding="utf-8"))
    if (data.get("schema") not in (1,2,3) or data.get("status")!="JOINT_GEOMETRY_ONLY"
            or data.get("frame")!=FRAME or data.get("joint_names")!=JOINTS
            or data.get("robot")!="robot1"
            or data.get("csv_sha256")!=hashlib.sha256(csv_path.read_bytes()).hexdigest()):
        raise PlanRejected("Stale or incompatible plan; reanalyse and export the exact CSV")
    clean_csv=data["schema"]==3
    if not clean_csv and "plan_sha256" in data:
        raise PlanRejected("Incompatible plan integrity schema")
    if clean_csv:
        metadata=dict(data)
        digest=metadata.pop("plan_sha256",None)
        try:
            expected=hashlib.sha256(json.dumps(metadata,sort_keys=True,separators=(",",":"),
                allow_nan=False).encode("utf-8")).hexdigest()
        except (TypeError,ValueError) as exc:
            raise PlanRejected("Invalid plan metadata") from exc
        if digest!=expected:
            raise PlanRejected("Plan integrity checksum mismatch; re-export the analysed route")
    with csv_path.open(newline="",encoding="utf-8-sig") as f:
        reader=csv.DictReader(f)
        if clean_csv and reader.fieldnames!=["t","x","y","z","qx","qy","qz","qw","group_id"]:
            raise PlanRejected("Invalid nine-column Cartesian CSV header")
        rows=list(reader)
    groups={}
    bore_flags={}
    csv_speeds={}
    repeat_flags={}
    previous=None
    for r in rows:
        gid=r["group_id"]
        if gid!=previous and gid in groups:
            raise PlanRejected("Non-contiguous CSV group")
        groups.setdefault(gid,[]).append([float(r[k]) for k in ("x","y","z","qx","qy","qz","qw")])
        source=r.get("surface_point_source","EXTERIOR")
        if source not in ("EXTERIOR","INTERNAL_BORE_SURFACE"):
            raise PlanRejected("Unknown CSV painting group provenance")
        bore_flags.setdefault(gid,set()).add(source=="INTERNAL_BORE_SURFACE")
        if "painting_speed_mm_s" in r:
            try:
                value=float(r["painting_speed_mm_s"])
            except (ValueError,TypeError) as exc:
                raise PlanRejected("Invalid CSV painting speed") from exc
            csv_speeds.setdefault(gid,set()).add(value)
        repeat_flags.setdefault(gid,[]).append(r.get("repeat_pass_start"))
        previous=gid
    sections=data["sections"]
    has_reset=any("repeat_reset" in section for section in sections)
    if not clean_csv and (data["schema"]==2)!=has_reset:
        raise PlanRejected("Incompatible repeat-reset plan schema")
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
        painting_passes(section)
        reset=section.get("repeat_reset")
        flags=repeat_flags[str(section["group_id"])]
        if not clean_csv and (has_reset or any(flag is not None for flag in flags)):
            expected=[str(int(reset is not None and i%reset["pose_points"]==0)) for i in range(len(p))]
            if flags!=expected:
                raise PlanRejected("CSV repeat pass markers do not match selected plan")
    speed=float(data["painting_speed_mm_s"])
    if not math.isfinite(speed) or speed<=0 or not math.isfinite(float(data["world_x_m"])):
        raise PlanRejected("Invalid painting speed or product position")
    bounds=data.get("at2_speed_range_mm_s")
    if bounds is not None:
        if (not clean_csv or not isinstance(bounds,list) or len(bounds)!=2 or
                any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in bounds)
                or not (20<=bounds[0]<=bounds[1]<=350 or (0<bounds[0]==bounds[1]<=350 and data.get("atx_certified_speed_mm_s")==bounds[0]))
                or "adaptive_min_paint_speed_mm_s" in data
                or speed!=max(s.get("painting_speed_mm_s",0) for s in sections)):
            raise PlanRejected("Invalid certified AT2 speed range")
    for section in sections:
        if clean_csv:
            if type(section.get("internal_bore")) is not bool or "painting_speed_mm_s" not in section:
                raise PlanRejected("Missing plan group provenance or selected speed")
            internal=section["internal_bore"]
        else:
            flags=bore_flags[str(section["group_id"])]
            if len(flags)!=1:
                raise PlanRejected("Mixed internal/exterior painting group")
            internal=True in flags
        selected=section.get("painting_speed_mm_s",speed)
        if (isinstance(selected,bool) or not isinstance(selected,(int,float))
                or not math.isfinite(selected) or not min(speed,20.)<=selected<=speed
                or (bounds is None and not internal and selected!=speed)
                or (bounds is not None and not bounds[0]<=selected<=bounds[1])):
            raise PlanRejected("Painting group speed outside approved range")
        if internal or "internal_bore" in section or "painting_speed_mm_s" in section:
            if section.get("internal_bore") is not internal or "painting_speed_mm_s" not in section:
                raise PlanRejected("Painting group bore provenance mismatch; regenerate and reanalyse")
        bore_surface_distance(section)
        if internal and data.get("internal_bore_speed_policy")!="configured_first_v1":
            raise PlanRejected("Old bore analysis; regenerate at configured speed first")
        gid=str(section["group_id"])
        if not clean_csv and (internal or csv_speeds) and csv_speeds.get(gid)!= {selected}:
            raise PlanRejected("CSV painting speed differs from analysed section")
    if "adaptive_min_paint_speed_mm_s" in data:
        minimum=data["adaptive_min_paint_speed_mm_s"]
        if isinstance(minimum,bool) or not isinstance(minimum,(int,float)) or minimum!=100. or speed!=150.:
            raise PlanRejected("Unsupported adaptive painting speed range")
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


def make_queue(job, initial, approach, prepare, *, intergroup_optimizer=None, paint_prepare=None, seam_model=None):
    """No motion here. Simulation alone may propose a local overlapping-seam repair."""
    queue=[]
    current=np.asarray(initial)
    expected_paints=0
    for i,section in enumerate(job["sections"]):
        if not section["segments"] or section["segments"][-1]["kind"]!="paint":
            raise PlanRejected("Missing painting segment")
        passes=execution_painting_passes(section,seam_model=seam_model)
        expected_paints+=len(passes)
        entry,current=first_group_entry(section,current,approach,prepare,initial_group=(i==0),
                                        intergroup_optimizer=intergroup_optimizer)
        queue.extend(entry)
        if "repeat_reset" in section:
            print(f"[CONTINUOUS REPEAT] Group {section['group_id']}: "
                  f"{section['repeat_reset']['count']} circles, one trajectory; certifying all closure edges.",flush=True)
        for part in passes:
            points=clean_positions(part["segments"][-1]["positions"])
            if not exact_q(current,points[0]):
                raise PlanRejected(f"Group {section['group_id']}: disconnected selected joint path")
            try:
                item=(paint_prepare(points,part) if paint_prepare is not None
                      else prepare(points,part["poses"]))
            except PlanRejected as exc:
                if "repeat_reset" in section:
                    raise PlanRejected(f"Group {section['group_id']}: continuous circular repeat rejected "
                                       f"by preflight: {exc}; no stop-and-restart fallback") from exc
                raise
            if item is None:
                raise PlanRejected("Empty painting trajectory")
            if (len(passes)>1 or "repeat_reset" in section) and (not exact_q(item["positions"][0],points[0])
                                 or not exact_q(item["positions"][-1],points[-1])):
                raise PlanRejected("Repeated-path timing changed the joint endpoints")
            queue.append(("paint",section["group_id"],item))
            current=item["positions"][-1]
    if sum(k=="paint" for k,_,_ in queue)!=expected_paints:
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
        self.real_dry_run=bool(getattr(args,"execute_real_dry_run",False))
        self.real_motion=bool(getattr(args,"execute_real",False))
        self.physical_execution=self.real_dry_run or self.real_motion
        # All hardware modes share every read-only validation and avoid ROS
        # monitor publishers (including any painting/spray events).
        self.real_preflight=bool(getattr(args,"preflight_real",False) or self.physical_execution)
        self.dry_run_authorized=False
        self.stationary_feedback_verified=False
        self.pending_real_goal=None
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
        # A fresh hardware check cannot stand in for measured feedback.
        self.stationary_feedback_verified=False
        from controller_manager_msgs.srv import ListHardwareComponents
        components=self.call("/controller_manager/list_hardware_components",ListHardwareComponents.Request()).component
        owners=verify_real_preflight_hardware(components,self.args.expected_hardware_plugin)
        if getattr(self,"physical_execution",getattr(self,"real_dry_run",False)):
            required={j+"/position" for j in JOINTS}
            claimed=[i.name for c in components for i in c.command_interfaces
                     if i.name in required and getattr(i,"is_available",False)
                     and getattr(i,"is_claimed",False)]
            if len(claimed)!=7 or set(claimed)!=required:
                raise PlanRejected("Real dry run requires all seven available, claimed position interfaces")
        self.verify_trajectory_controller()
        print(f"[REAL PREFLIGHT] Identified {self.args.expected_hardware_plugin}: {', '.join(owners)}; identity check only.",flush=True)

    def _measured_state_callback(self,msg):
        self.measured_state=(time.monotonic(),msg)

    def verify_measured_stationary(self,expected):
        self.stationary_feedback_verified=False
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
            if getattr(self.args,"ready_position_only",False) or (getattr(self,"physical_execution",getattr(self,"real_dry_run",False))
                    and not getattr(self,"dry_run_authorized",False)):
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
            self.stationary_feedback_verified=True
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
        if getattr(self,"physical_execution",getattr(self,"real_dry_run",False)):
            required={j+"/position" for j in JOINTS}
            matches=[c for c in controllers if c.name=="left_joint_trajectory_controller"]
            if len(matches)!=1 or set(getattr(matches[0],"claimed_interfaces",[]))!=required:
                raise PlanRejected("Real dry run requires exclusive Robot 1 position controller claims")
            for c in controllers:
                if c.name!="left_joint_trajectory_controller" and c.state=="active":
                    if any(str(i).split("/")[0] in JOINTS for i in getattr(c,"claimed_interfaces",[])):
                        raise PlanRejected("Competing Robot 1 command controller")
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
            if getattr(self,"physical_execution",getattr(self,"real_dry_run",False)):
                req.names=[f"constraints.{j}.trajectory" for j in JOINTS]+[
                    f"constraints.{j}.goal" for j in JOINTS]+[
                    "constraints.stopped_velocity_tolerance","constraints.goal_time"]
                values=self.call("/left_joint_trajectory_controller/get_parameters",req).values
                self.dry_run_tolerances=dry_run_controller_tolerances(values,PT)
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

    def prepare_paint(self,points,section):
        internal=section.get("internal_bore",False)
        speed=float(section.get("painting_speed_mm_s",self.speed*1000.))/1000.
        # The selected speed has already passed the configured-first analysis.
        # Revalidate it exactly; never silently change a commissioned plan.
        # Replay the new AT2 short exterior profile in simulation only.
        # It is never an authorization to use spray-off loops on hardware.
        short_surface=(not internal and not getattr(self,"real_preflight",False)
            and getattr(self,"at2_adaptive_speed",False)
            and (section.get("timing") or {}).get("profile")=="SPRAY_OFF_LEADS_C2"
            and short_surface_stroke(section["poses"],speed))
        return self.prepare(points,section["poses"],paint_speed=speed,internal_bore=internal,
                            surface_distance_m=bore_surface_distance(section),
                            short_surface=short_surface)

    def prepare(self,points,poses,*,fast_intergroup=False,paint_speed=None,internal_bore=False,surface_distance_m=None,
                short_surface=False):
        checked_lead=None
        maximum_speed=(paint_speed if paint_speed is not None else self.speed)*1.05 if internal_bore else None
        def check(plan):
            nonlocal checked_lead
            samples=list(validation_samples(plan))
            if poses is not None:
                validate_paint_geometry(plan,self.model,poses,samples,maximum_speed=maximum_speed,surface_distance_m=surface_distance_m)
            for t,q in samples:
                self.check_cancel()
                key=np.asarray(q,dtype=np.float64).tobytes()
                if key not in self.checked:
                    self.validity(q,f"{'Painting' if poses is not None else 'Transfer'} sample at {t:.4f}s",
                                  candidate=poses is None)
                    self.checked.add(key)
            print(f"[PREFLIGHT] {'PAINT' if poses is not None else 'TRANSFER'}: "
                  f"{plan['duration']:.3f}s, {len(samples)} collision samples"
                  + (f", cruise {paint_timing_summary(plan)['min_cruise_mm_s']:.1f}–{paint_timing_summary(plan)['max_cruise_mm_s']:.1f} mm/s, "
                     f"{plan.get('speed_profile','SYMMETRIC_COSINE')}, "
                     f"ramps {plan['ramp']:.3f}/{plan.get('ramp_end',plan['ramp']):.3f}s"
                     if poses is not None else ""),flush=True)
            if "paint_window" in plan:
                checked_lead=plan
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
        def geometry_check(candidate):
            validate_paint_geometry(candidate,self.model,poses,list(validation_samples(candidate)),maximum_speed=maximum_speed,surface_distance_m=surface_distance_m)
        plan=retime_paint(points,self.model,self.velocity,self.acceleration,paint_speed=self.speed if paint_speed is None else paint_speed,jerk=self.jerk,surface_distance_m=surface_distance_m,
                          minimum_speed=None if internal_bore else getattr(self,"adaptive_min_speed",None),geometry_check=geometry_check,
                          short_stroke=len(poses)<=3 or (short_surface and not getattr(self,"real_preflight",False)),
                          spray_off_leads=True,lead_check=check,
                          fixed_adaptive_speed=getattr(self,"at2_adaptive_speed",False) and not getattr(self,"real_preflight",False))
        if plan is not None and checked_lead is not plan:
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
            if getattr(self.args,"ready_position_only",False) or (getattr(self,"physical_execution",getattr(self,"real_dry_run",False))
                    and not getattr(self,"dry_run_authorized",False)):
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

    def prepare_real_dry_run(self,queue,section):
        return Runtime.prepare_physical_queue(self,queue,[{**section,"group_id":queue[0][1]}])

    def prepare_physical_queue(self,queue,sections):
        prepared=[]
        by_group={str(section["group_id"]):execution_painting_passes(section) for section in sections}
        pass_index={}
        for kind,gid,original in queue:
            factor=(self.args.spray_off_speed_factor if getattr(self,"real_motion",False)
                    and kind!="paint" else DRY_RUN_MAX_SPEED_FACTOR)
            plan=dry_run_plan(original,self.model,self.velocity,self.acceleration,self.jerk,speed_factor=factor)
            # Re-validate the slowed spline in the same spatial/time sampling
            # policy. Only cache exact previously validated joint positions.
            samples=list(validation_samples(plan))
            if kind=="paint":
                key=str(gid)
                parts=by_group[key]
                index=pass_index.get(key,0)
                if index>=len(parts):
                    raise PlanRejected("Unexpected repeated paint segment")
                part=parts[index]
                pass_index[key]=index+1
                validate_paint_geometry(plan,self.model,part["poses"],samples,
                    maximum_speed=float(part["painting_speed_mm_s"])/1000.*1.05
                    if part.get("internal_bore",False) else None,
                    surface_distance_m=bore_surface_distance(part))
            for t,q in samples:
                self.check_cancel()
                key=np.asarray(q,dtype=np.float64).tobytes()
                if key not in self.checked:
                    self.validity(q,f"Dry-run {kind} sample at {t:.4f}s")
                    self.checked.add(key)
            label="REAL MOTION PREFLIGHT" if getattr(self,"real_motion",False) else "DRY RUN PREFLIGHT"
            print(f"[{label}] {kind}: {plan['duration']:.3f}s; "
                  f"{plan['dry_run_factor']}x time dilation; {len(samples)} collision samples",flush=True)
            prepared.append((kind,gid,plan))
        for gid,parts in by_group.items():
            if pass_index.get(gid,0)!=len(parts):
                raise PlanRejected("Incomplete physical painting preflight")
        return prepared

    def require_real_dry_run_clearance(self):
        if (not getattr(self,"physical_execution",getattr(self,"real_dry_run",False)) or not self.real_preflight
                or getattr(self,"feedback_velocity_unresolved",False)
                or not getattr(self,"stationary_feedback_verified",False)):
            raise PlanRejected("Physical motion blocked: a verified stationary position and velocity feedback window is required; no motion permission")

    def authorize_real_dry_run(self):
        self.require_real_dry_run_clearance()
        if not sys.stdin.isatty():
            raise PlanRejected("Real dry run requires the operator's interactive terminal")
        print("Qualified operator only: verify physical product pose, exclusion zone, "
              "safety interlocks, independent stop, approved hardware limits, "
              "and physically isolated spray/conveyor. No software confirmation "
              "substitutes for these safeguards.",flush=True)
        if input(f"Type {DRY_RUN_CONFIRMATION} to continue: ").strip()!=DRY_RUN_CONFIRMATION:
            raise PlanRejected("Real dry run not authorized by operator")
        self.check_cancel()

    def authorize_real_motion(self):
        self.require_real_dry_run_clearance()
        print("Qualified operator only: verify the actual product pose, stationary conveyor, "
              "physically isolated spray, exclusion zone, safety interlocks and independent stop. "
              f"Type {REAL_MOTION_CONFIRMATION} to authorize motion.",flush=True)
        print("[REAL MOTION AUTHORIZATION REQUIRED]",flush=True)
        deadline=time.monotonic()+120.
        while time.monotonic()<deadline:
            self.check_cancel()
            if select.select([sys.stdin],[],[],.1)[0]:
                if sys.stdin.readline().strip()!=REAL_MOTION_CONFIRMATION:
                    raise PlanRejected("Physical motion authorization declined")
                self.check_cancel()
                return
        raise PlanRejected("Physical motion authorization timed out")

    def execute_real_segment(self,plan):
        """Explicit controller action with error tolerances, no spray events."""
        self.require_real_dry_run_clearance()
        if not self.dry_run_authorized:
            raise PlanRejected("Real dry run has no current operator authorization")
        from control_msgs.action import FollowJointTrajectory
        from control_msgs.msg import JointTolerance
        from trajectory_msgs.msg import JointTrajectoryPoint
        from action_msgs.msg import GoalStatus
        from rclpy.action import ActionClient
        from moveit_msgs.srv import GetPlanningScene,GetStateValidity
        from moveit_msgs.msg import PlanningSceneComponents as C
        from rcl_interfaces.srv import GetParameters
        from rcl_interfaces.msg import ParameterType as PT
        if self.executor is None:
            self.executor=ActionClient(self.node,FollowJointTrajectory,
                "/left_joint_trajectory_controller/follow_joint_trajectory")
        if not self.executor.wait_for_server(timeout_sec=5.):
            raise PlanRejected("Real dry run: trajectory action unavailable")
        self.recheck(plan["positions"][0])
        self.require_real_dry_run_clearance()
        goal=FollowJointTrajectory.Goal()
        goal.trajectory.joint_names=JOINTS
        for t,p,v,a in zip(plan["times"],plan["positions"],plan["velocities"],plan["accelerations"]):
            point=JointTrajectoryPoint(positions=p.tolist(),velocities=v.tolist(),accelerations=a.tolist())
            point.time_from_start.sec,point.time_from_start.nanosec=divmod(round(t*1e9),10**9)
            goal.trajectory.points.append(point)
        path_tol,goal_tol,stop_tol,goal_time=self.dry_run_tolerances
        goal.path_tolerance=[JointTolerance(name=j,position=p) for j,p in zip(JOINTS,path_tol)]
        goal.goal_tolerance=[JointTolerance(name=j,position=p,velocity=stop_tol) for j,p in zip(JOINTS,goal_tol)]
        goal.goal_time_tolerance.sec,goal.goal_time_tolerance.nanosec=divmod(
            round(goal_time*1e9),10**9)
        # An explicit absolute start makes tracking independent of optional
        # controller time_from_start feedback, including ROS Humble.
        tracking=None
        feedback_error=None
        last_t=-1.
        def on_feedback(message):
            nonlocal tracking,feedback_error,last_t
            try:
                q,t=check_dry_run_tracking(message.feedback,plan,self.model,self.velocity,
                    scheduled_start=scheduled_start,now=self.node.get_clock().now().nanoseconds/1e9)
                if t<last_t:
                    raise PlanRejected("Real dry run: controller trajectory clock moved backward")
                last_t=t
                tracking=(time.monotonic(),q)
            except (ValueError,RuntimeError,TypeError,IndexError) as exc:
                feedback_error=exc
        self.check_cancel()
        self.validity(plan["positions"][0],"Real dry-run start state")
        # If the final validation took too long, reschedule before sending
        # the first command, never send a timestamp already in the past.
        start_ns=self.node.get_clock().now().nanoseconds+500_000_000
        goal.trajectory.header.stamp.sec,goal.trajectory.header.stamp.nanosec=divmod(start_ns,10**9)
        scheduled_start=start_ns/1e9
        self.pending_real_goal=self.executor.send_goal_async(goal,feedback_callback=on_feedback)
        deadline=time.monotonic()+2.
        while not self.pending_real_goal.done():
            # Preserve the pending goal handle for cancellation in close().
            if (time.monotonic()>deadline or self.cancel or feedback_error is not None
                    or self.node.get_clock().now().nanoseconds/1e9>=scheduled_start):
                raise PlanRejected("Real dry run: goal acknowledgement failed before scheduled start; use independent stop if motion is uncertain")
            self.ros.spin_once(self.node,timeout_sec=.02)
        self.active=self.pending_real_goal.result()
        self.pending_real_goal=None
        if self.active is None or not self.active.accepted:
            self.active=None
            raise PlanRejected("Real dry run: controller rejected goal")
        if self.node.get_clock().now().nanoseconds/1e9>=scheduled_start:
            raise PlanRejected("Real dry run: acknowledgement arrived after scheduled start; cancelling")
        result=self.active.get_result_async()
        started=time.monotonic()
        deadline=started+plan["duration"]+3.
        next_check=started
        checks=[]
        last_feedback_stamp=None
        while not result.done():
            self.check_cancel()
            self.ros.spin_once(self.node,timeout_sec=.02)
            now=time.monotonic()
            if feedback_error is not None:
                raise PlanRejected(str(feedback_error))
            if now>deadline:
                raise PlanRejected("Real dry run: execution timed out")
            if (tracking is None and self.node.get_clock().now().nanoseconds/1e9>scheduled_start+DRY_RUN_FEEDBACK_TIMEOUT
                    or tracking is not None and now-tracking[0]>DRY_RUN_FEEDBACK_TIMEOUT):
                raise PlanRejected("Real dry run: controller tracking feedback missing or stale")
            if self.measured_state is None:
                if now-started>DRY_RUN_FEEDBACK_TIMEOUT:
                    raise PlanRejected("Real dry run: missing independent joint states")
            else:
                received,msg=self.measured_state
                stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
                ros_now=self.node.get_clock().now().nanoseconds*1e-9
                if (now-received>DRY_RUN_FEEDBACK_TIMEOUT or not 0<stamp
                        or not -.1<=ros_now-stamp<=DRY_RUN_FEEDBACK_TIMEOUT
                        or last_feedback_stamp is not None and stamp<last_feedback_stamp):
                    raise PlanRejected("Real dry run: stale or invalid independent joint states")
                last_feedback_stamp=stamp
                q,v=feedback_arrays(msg)
                assert_real_position_bounds(self.model,q,"Measured dry-run feedback")
                if np.any(np.abs(v)>np.minimum(self.velocity,DRY_RUN_MAX_JOINT_VELOCITY)):
                    raise PlanRejected("Real dry run: independent measured velocity exceeds commissioning ceiling")
                if tracking is not None:
                    # Allow only the displacement explainable by asynchronous
                    # sample reception at the already reduced velocity cap.
                    tolerance=DRY_RUN_TRACK_TOL+np.minimum(self.velocity,DRY_RUN_MAX_JOINT_VELOCITY)*abs(received-tracking[0])
                    if np.any(np.abs(q-tracking[1])>tolerance):
                        raise PlanRejected("Real dry run: independent joint states disagree with controller feedback")
            if now>=next_check and not checks and self.measured_state is not None:
                names=self.node.get_node_names_and_namespaces()
                if any(names.count((n,"/"))!=1 for n in
                       ("move_group","controller_manager","left_joint_trajectory_controller")):
                    raise PlanRejected("Real dry run: controller graph changed")
                req=GetPlanningScene.Request()
                req.components.components=(C.ROBOT_STATE|C.ROBOT_STATE_ATTACHED_OBJECTS|
                    C.WORLD_OBJECT_GEOMETRY|C.ALLOWED_COLLISION_MATRIX|C.TRANSFORMS|C.OCTOMAP|
                    C.LINK_PADDING_AND_SCALING)
                valid=GetStateValidity.Request()
                valid.group_name=GROUP
                valid.robot_state=self.state_with(q)
                parameters=GetParameters.Request()
                parameters.names=["robot_description",*self.parameter_names]
                checks=[(self.clients["/get_planning_scene"].call_async(req),"scene",now),
                        (self.clients["/check_state_validity"].call_async(valid),"state",now),
                        (self.clients["/move_group/get_parameters"].call_async(parameters),"limits",now)]
                next_check=now+.25
            for future,kind,when in checks[:]:
                if future.done():
                    reply=future.result()
                    if reply is None:
                        raise PlanRejected("Real dry run: live collision check returned no result")
                    if kind=="scene":
                        assert_scene_unchanged(self.initial_scene_signature,self.scene_signature(reply.scene),
                                               "during real dry run")
                    elif kind=="limits":
                        urdf,limits=robot_parameter_snapshot(self.parameter_names,reply.values,PT)
                        assert_robot_parameters_unchanged(self.robot_description,self.limit_parameters,urdf,limits)
                    elif not reply.valid:
                        raise PlanRejected("Real dry run: measured robot state is collision-invalid")
                    checks.remove((future,kind,when))
                elif now-when>.5:
                    raise PlanRejected("Real dry run: live collision recheck timed out")
        self.check_cancel()
        if feedback_error is not None:
            raise PlanRejected(str(feedback_error))
        response=result.result()
        # Keep the goal handle for close() if the terminal outcome is unknown.
        status=getattr(response,"status",None)
        if status in (GoalStatus.STATUS_SUCCEEDED,GoalStatus.STATUS_CANCELED,
                      GoalStatus.STATUS_ABORTED):
            self.active=None
        result_detail=real_action_result_details(response,
                    succeeded_status=GoalStatus.STATUS_SUCCEEDED,
                    successful_code=FollowJointTrajectory.Result.SUCCESSFUL)
        print(f"[REAL ACTION RESULT] {result_detail}; "
              f"last_t={last_t:.6f}s; planned_duration={plan['duration']:.6f}s; "
              f"feedback_age_s={None if tracking is None else round(time.monotonic()-tracking[0],6)}",
              flush=True)
        # ROS action results and feedback are separate callbacks. A successful
        # result may be delivered before the already queued final feedback.
        finish_physical_tracking(lambda:(tracking,last_t),lambda:feedback_error,
                    duration=plan["duration"],
                    spin_once=lambda timeout:self.ros.spin_once(self.node,timeout_sec=timeout),
                    check_cancel=self.check_cancel,clock=time.monotonic)
        print(f"[REAL ACTION TRACKING VERIFIED] last_t={last_t:.6f}s; "
              f"planned_duration={plan['duration']:.6f}s",flush=True)
        for future,kind,when in checks:
            while not future.done() and time.monotonic()-when<=.5:
                self.check_cancel()
                self.ros.spin_once(self.node,timeout_sec=.02)
            if not future.done():
                raise PlanRejected("Real dry run: outstanding collision check at motion completion")
            reply=future.result()
            if reply is None:
                raise PlanRejected("Real dry run: missing final live collision response")
            if kind=="scene":
                assert_scene_unchanged(self.initial_scene_signature,self.scene_signature(reply.scene),
                                       "at real dry-run completion")
            elif kind=="limits":
                urdf,limits=robot_parameter_snapshot(self.parameter_names,reply.values,PT)
                assert_robot_parameters_unchanged(self.robot_description,self.limit_parameters,urdf,limits)
            elif not reply.valid:
                raise PlanRejected("Real dry run: measured state collision-invalid at completion")
        self.recheck(plan["positions"][-1])
        self.require_real_dry_run_clearance()

    def run(self,job):
        real_preflight=getattr(self,"real_preflight",False)
        real_dry_run=getattr(self,"real_dry_run",False)
        real_motion=getattr(self,"real_motion",False)
        physical_execution=real_dry_run or real_motion
        if real_motion:
            require_physical_painting_speed(job)
        if real_dry_run:
            section=require_one_dry_run_group(job)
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
        # The legacy adaptive retiming profile is simulation-only. Certified
        # AT2 section speeds are replayed with all existing commissioning gates.
        self.adaptive_min_speed=(float(job["adaptive_min_paint_speed_mm_s"])/1000.
                                 if not real_preflight and "adaptive_min_paint_speed_mm_s" in job else None)
        self.at2_adaptive_speed="at2_speed_range_mm_s" in job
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
            if physical_execution:
                assert_ready_position_margin(self.model,start)
            self.verify_measured_stationary(start)
            if physical_execution:
                self.require_real_dry_run_clearance()
        self.validity(start,"Current robot state" if real_preflight else "Current simulation robot state")
        self.validity(first_target,"First painting joint state")
        print("[APPROACH] Current state and first painting joint state are collision-valid.",flush=True)
        queue=make_queue(job,start,self.approach,self.prepare,intergroup_optimizer=self.optimized_intergroup,
                         paint_prepare=self.prepare_paint if self.at2_adaptive_speed or any(s.get("internal_bore") for s in job["sections"]) else None,
                         # Original CAD surface/roll constraints are not stored in
                         # these legacy sidecars. Do not authorize a modified
                         # seam for physical motion using simulation checks alone.
                         seam_model=self.model if not real_preflight else None)
        self.recheck(start)
        self.emit("JOB_PREFLIGHT_COMPLETED",f"{len(job['sections'])} groups; {len(queue)} segments; no motion issued")
        if physical_execution:
            self.require_real_dry_run_clearance()
            queue=(self.prepare_physical_queue(queue,job["sections"]) if real_motion
                   else self.prepare_real_dry_run(queue,section))
            self.recheck(start)
            if real_motion:
                self.authorize_real_motion()
            else:
                self.authorize_real_dry_run()
            self.recheck(start)
            self.require_real_dry_run_clearance()
            self.dry_run_authorized=True
            try:
                for kind,gid,plan in queue:
                    label="REAL MOTION" if real_motion else "REAL DRY RUN"
                    print(f"[{label}] {kind} group {gid}; spray disabled externally; "
                          f"duration={plan['duration']:.3f}s",flush=True)
                    self.execute_real_segment(plan)
            finally:
                self.dry_run_authorized=False
            if real_motion:
                print(f"[REAL MOTION COMPLETED] {len(job['sections'])} groups; no spray commands issued.",flush=True)
            else:
                print("[REAL DRY RUN COMPLETED] One group; no spray commands issued.",flush=True)
            return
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
        for index,(kind,gid,plan) in enumerate(queue):
            self.recheck(plan["positions"][0])
            if kind=="paint":
                if first:
                    self.emit("PAINTING_START","Starting validated simulation painting")
                    first=False
                detail={"group_id":gid}
                if "paint_window" in plan:
                    # Simulation only: describe the planned spray window, never
                    # issue physical spray commands or pretend a wall clock is
                    # controller feedback. The action remains one continuous C2 path.
                    detail["paint_window_s"]=list(plan["paint_window"])
                    detail["spray_commands"]=False
                    print(f"[SIMULATION SPRAY WINDOW] Group {gid}: {plan['paint_window']}; "
                          "lead-in/out are spray-off motion; no spray commands.",flush=True)
                if index==0 or queue[index-1][:2]!=("paint",gid):
                    self.emit("GROUP_START",f"Group {gid}",detail)
            self.execute(plan)
            if kind=="paint" and (index+1==len(queue) or queue[index+1][:2]!=("paint",gid)):
                self.emit("GROUP_END",f"Group {gid} completed",{"group_id":gid})
        self.emit("RECORD_STOP","Simulation recording completed")
        self.emit("PROGRAM_END","CSV TCP PATH COMPLETED")

    def close(self):
        pending=getattr(self,"pending_real_goal",None)
        if pending is not None:
            print("[REAL STOP REQUESTED] Awaiting goal acknowledgement for cancellation; "
                  "use the independent stop if motion is uncertain.",flush=True)
            self.ros.spin_until_future_complete(self.node,pending,timeout_sec=5.)
            if pending.done():
                self.active=pending.result()
            else:
                print("[REAL STOP UNCONFIRMED] Pending action acknowledgement; use independent stop.",flush=True)
        if self.active is not None and self.active.accepted:
            if getattr(self,"physical_execution",getattr(self,"real_dry_run",False)):
                print("[REAL STOP REQUESTED] Cancelling controller goal; "
                      "use the independent stop if motion is uncertain.",flush=True)
            future=self.active.cancel_goal_async()
            self.ros.spin_until_future_complete(self.node,future,timeout_sec=5.)
            if getattr(self,"physical_execution",getattr(self,"real_dry_run",False)):
                if not future.done() or future.result() is None or not future.result().goals_canceling:
                    print("[REAL STOP UNCONFIRMED] Cancel not acknowledged; use independent stop.",flush=True)
                else:
                    result=self.active.get_result_async()
                    self.ros.spin_until_future_complete(self.node,result,timeout_sec=5.)
                    if not result.done():
                        print("[REAL STOP UNCONFIRMED] No terminal result; use independent stop.",flush=True)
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
    modes.add_argument("--execute-real-dry-run",action="store_true",
                        help="Explicit interactive one-group real commissioning dry run; no spray commands")
    modes.add_argument("--execute-real",action="store_true",
                        help="Supervised physical motion of all validated groups, spray isolated")
    parser.add_argument("--spray-off-speed-factor",type=float,default=DRY_RUN_MAX_SPEED_FACTOR,
                        help="Maximum transfer speed fraction of validated timing (0, 0.1]")
    parser.add_argument("--ready-position-only",action="store_true",
                        help="Check the current operator-established pose; no approach planning or motion")
    parser.add_argument("--expected-hardware-plugin",help="Exact Robot 1 hardware plugin reported by ros2 control list_hardware_components")
    parser.add_argument("--stationary-world-x",type=float,required=True,
                        help="Operator-confirmed stationary product World X (m)")
    args=parser.parse_args()
    if args.ready_position_only and not args.preflight_real:
        parser.error("--ready-position-only requires --preflight-real")
    if (args.preflight_real or args.execute_real_dry_run or args.execute_real)!=bool(args.expected_hardware_plugin):
        parser.error("Real modes require --expected-hardware-plugin; simulation must not specify one")
    if (args.execute_real_dry_run or args.execute_real) and args.expected_hardware_plugin!="openarmx_hardware/OpenArmX_v10HW":
        parser.error("Real dry run supports only the reviewed OpenArmX V10 hardware plugin")
    if not 0<args.spray_off_speed_factor<=DRY_RUN_MAX_SPEED_FACTOR:
        parser.error("Spray-off speed factor must be in (0, 0.1]")
    if not 0<args.velocity_scale<=1 or not 0<args.acceleration_scale<=1:
        parser.error("Motion scales must be in (0, 1]")
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    runtime=None
    try:
        job=load_job(args.csv)
        if args.execute_real_dry_run:
            require_one_dry_run_group(job)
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


