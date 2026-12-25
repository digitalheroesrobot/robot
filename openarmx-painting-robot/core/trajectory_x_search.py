"""Robot 1 stationary candidate search; never combines independent X plans."""
from collections import OrderedDict
from contextlib import ExitStack
import copy
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
import tempfile
import time
import threading
import uuid

import numpy as np

from core.standard_x_candidates import _array_hash


def archive_directory():
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home()/".local/share") / "openarmx-painting-robot/world_x_candidates"


def cad_signature(vertices_mm, faces, labels, allowed):
    return _array_hash(np.asarray(vertices_mm,dtype="<f8"),np.asarray(faces,dtype="<i8"),
                       np.asarray(labels,dtype="<i8"),np.asarray(allowed,dtype=np.uint8))


def ordered_groups(records):
    """Preserve all source strokes; surface IDs are independent of export group IDs."""
    groups=OrderedDict()
    for row in records:
        archive=row.get("_standard_world_x_candidate_archive_id")
        surface=row.get("surface_group_id")
        batch=row.get("_standard_confirmed_x_batch_id")
        if (archive or batch) and surface is not None:
            key=("surface",str(archive or batch),int(surface))
        else:
            key=("route","",int(row.get("group_id",int(row.get("stroke_id",0))+1)))
        groups.setdefault(key,[]).append(copy.deepcopy(row))
    return groups


def archive_positions(key, rows, *, world_product, world_robot, cad_sha256,
                      profile, spacing, tilt, motion, directory=None, robot_name="robot1"):
    """Only use archive Xs as hints. Never reuse geometric scores as validation.

    Older archives cannot fingerprint the final edited record representation.
    Count/identity/context checks prevent accidental cross-product reuse; every
    present row (including edits) must be freshly checked by AT2.
    """
    current=float(world_product[0,3])
    if key[0]!="surface":
        return [current],"No saved surface group; current X only."
    try:
        archive_id=uuid.UUID(key[1]).hex
        if archive_id!=key[1]:
            raise ValueError("Invalid archive ID")
        path=Path(directory or archive_directory())/(archive_id+".json")
        if path.stat().st_size>20_000_000:
            raise ValueError("Archive too large")
        a=json.loads(path.read_text(encoding="utf-8"))
        p=np.asarray(a["world_product_m"],float)
        r=np.asarray(a["world_robot_m"],float)
        expected=world_product.copy(); expected[0,3]=p[0,3]
        if (a["schema_version"]!=1 or a["status"]!="GEOMETRIC_CANDIDATES_ONLY"
                or a["robot"]!=robot_name or a["archive_id"]!=archive_id
                or a["cad_sha256"]!=cad_sha256 or p.shape!=(4,4) or r.shape!=(4,4)
                or not np.allclose(p,expected,atol=1e-8,rtol=0)
                or not np.allclose(r,world_robot,atol=1e-8,rtol=0)
                or a["profile"]!=profile or float(a["waypoint_spacing_mm"])!=float(spacing)
                or float(a["geometry_tilt_deg"])!=float(tilt)):
            raise ValueError("Saved geometry context differs; regenerate standard waypoints")
        g=a["groups"][str(key[2])]
        if (int(g["retained_waypoint_count"])!=len(rows)
                or any(int(row.get("surface_id",-1)) not in g["surface_ids"] for row in rows)):
            raise ValueError("Saved group membership/count differs; regenerate standard waypoints")
        lo,hi=float(motion["workspace_x_min_m"]),float(motion["workspace_x_max_m"])
        search=a["search"]
        if (not np.isfinite([lo,hi,search["min_x_m"],search["max_x_m"]]).all()
                or lo>hi or search["min_x_m"]>search["max_x_m"]):
            raise ValueError("Invalid search bounds")
        values=[float(x) for x in g["positions_m"]]
        if (len(values)!=int(g["count"]) or not np.isfinite(values).all()
                or any(x<search["min_x_m"]-1e-9 or x>search["max_x_m"]+1e-9 for x in values)):
            raise ValueError("Invalid saved X samples")
        # Current X always gets its original full analysis, even outside the scan.
        alternatives=sorted({x for x in values if lo-1e-9<=x<=hi+1e-9 and abs(x-current)>1e-9},
                            key=lambda x:(abs(x-current),x))
        qualifier=(" Original generation did not establish full surface coverage."
                   if g.get("status")!="FULL_SAMPLE_COVERAGE_AND_RETENTION" or not g.get("source_route_unchanged")
                   else "")
        return [current,*alternatives],f"{len(alternatives)} archived geometric candidates (hints only)."+qualifier
    except (OSError,ValueError,TypeError,KeyError,IndexError,OverflowError) as exc:
        return [current],f"Saved candidates unavailable: {exc}. Current X only."


def complete_result(result, n, x, source_rows=None, robot_name="robot1"):
    """PASS markers alone do not prove full dynamics or a complete joint plan."""
    if (result.get("at3_rejected") or result.get("stopped") or result.get("input_count")!=n or result.get("pass_count")!=n
            or result.get("fail_count")!=0 or result.get("unprocessed_count")!=0
            or result.get("painting_plan_error")):
        return False
    rows=result.get("results") or []
    plan=result.get("painting_plan") or {}
    dynamics=result.get("fixed_x_dynamics") or {}
    if (len(rows)!=n or any(row.get("index")!=i or row.get("status")!="PASS" for i,row in enumerate(rows))
            or plan.get("robot")!=robot_name or plan.get("status")!="JOINT_GEOMETRY_ONLY"
            or dynamics.get("joint_candidate_error") or not np.isclose(plan.get("world_x_m",np.nan),x,atol=1e-9,rtol=0)):
        return False
    if robot_name in ("robot2","robot3") and (plan.get("frame")!=f"openarmx_{robot_name}_body_link0" or
            plan.get("joint_names")!=[f"openarmx_{robot_name}_left_joint{i}" for i in range(1,8)]):
        return False
    sections=plan.get("sections") or []
    dyn=dynamics.get("sections") or []
    if not sections or len(sections)!=len(dyn):
        return False
    covered=[]
    # AT2 may rescue failed strokes by creating multiple new stop/start
    # sections. AT3 must not count that as a complete continuous source stroke.
    if source_rows is not None:
        expected=[]
        previous=None
        for i,row in enumerate(source_rows,1):
            key=(int(row.get("group_id",int(row.get("stroke_id",0))+1)),
                 int(row.get("stroke_id",row.get("group_id",1))))
            if key!=previous: expected.append([])
            expected[-1].append(i); previous=key
        if [s.get("source_rows") for s in sections]!=expected:
            return False
    for s,d in zip(sections,dyn):
        ids=s.get("source_rows") or []
        if (not ids or ids!=d.get("source_rows") or s.get("section")!=d.get("section")
                or d.get("status")!="PREFLIGHT_PASSED" or d.get("reason")
                or not d.get("timing") or len(s.get("poses",[]))!=len(ids)
                or not s.get("segments") or s["segments"][-1].get("kind")!="paint"):
            return False
        covered.extend(ids)
    return covered==list(range(1,n+1))


def _rank_alternatives(scene, rows, source_unit, base, remaining, current, axis,
                       result, report, stopped, log):
    """Optional numerical ordering, with authoritative scene errors propagated."""
    model_context = scene.ranking_context()
    try:
        from core.compute_backend import get_backend
        from AT3_Ranking import rank_positions
        from Axial_IK import AxialIK
        from scipy.spatial.transform import Rotation
        from core.trajectory_reachability import _unit_scale_to_meters, _normalized_quaternion

        model = AxialIK(
            model_context["robot_description"], "openarmx_body_link0",
            "openarmx_left_hand_tcp", [f"openarmx_left_joint{i}" for i in range(1, 8)])
        p = np.asarray([r["nozzle_point_product"] for r in rows], float)
        p = (p * _unit_scale_to_meters(source_unit)) @ base[:3, :3].T + base[:3, 3]
        orientations = base[:3, :3] @ Rotation.from_quat(
            [_normalized_quaternion(r["quaternion_product_xyzw"]) for r in rows]).as_matrix()
        failed = result.get("failed_indices") or [
            r["index"] for r in result.get("results", []) if r.get("status") != "PASS"]
        ranked, info = rank_positions(
            model, model_context["joints"], p, orientations, remaining, current,
            axis, get_backend(), failed=failed, stopped=stopped, log=log)
        report["ranking"] = info
        return ranked
    except (ValueError, TypeError, KeyError, ImportError, RuntimeError, ArithmeticError) as exc:
        log(f"[AT3 RANK] Optional ranking unavailable: {exc}; original X order retained.")
        return remaining


def search(records, product_transform, source_unit, reachability_dir, *,
           robot_product_transform, product_world_x_m, world_x_robot_direction,
           search_context, progress_callback=None, stop_event=None, scene_factory=None,
           analyse=None, confirmed_only=False, retain_jobs=False, **kwargs):
    """Validate confirmed groups sequentially; AT3 may search saved Xs with isolated workers.

    Independent group diagnostics only. No edits, no execution sidecar, and no
    claim of a moving-conveyor schedule or inter-group transfer across X.
    """
    from core.trajectory_reachability import analyze_interactive_trajectory
    production=analyse is None
    analyse=analyse or analyze_interactive_trajectory
    scene_factory=scene_factory or SceneSession
    robot_name=kwargs.get("robot_name")
    if robot_name not in ("robot1","robot2","robot3") or not kwargs.get("fixed_x_filter"):
        raise ValueError("Stationary analysis requires Robot 1, 2 or 3.")
    active=os.environ.get("OPENARMX_ANALYSIS_ROBOT")
    if production and active in ("robot2","robot3") and active!=robot_name:
        raise RuntimeError("Stationary request does not match the active isolated robot")
    if robot_name in ("robot2","robot3") and production and active!=robot_name:
        from core.robot3_stationary import run_stationary
        return run_stationary(records,product_transform,source_unit,reachability_dir,
            robot_product_transform=robot_product_transform,product_world_x_m=product_world_x_m,
            world_x_robot_direction=world_x_robot_direction,search_context=search_context,
            progress_callback=progress_callback,stop_event=stop_event,confirmed_only=confirmed_only,
            retain_jobs=retain_jobs,**kwargs)
    log=progress_callback or (lambda _:None)
    stopped=lambda: stop_event is not None and stop_event.is_set()
    context=dict(search_context)
    vertices=context.pop("vertices_m"); faces=context.pop("faces")
    base=np.asarray(robot_product_transform,float)
    axis=np.asarray(world_x_robot_direction,float)
    current=float(product_world_x_m)
    if (base.shape!=(4,4) or axis.shape!=(3,) or not np.isfinite(base).all()
            or not np.isfinite(axis).all() or not np.isclose(np.linalg.norm(axis),1.,atol=1e-8,rtol=0)):
        raise ValueError("Invalid robot pose context")
    if (not np.isfinite(current) or not np.isclose(current,context["world_product"][0,3],atol=1e-9,rtol=0)
            or not np.allclose(np.linalg.inv(context["world_robot"])@context["world_product"],base,atol=1e-8,rtol=0)
            or not np.allclose(context["world_robot"][:3,:3].T@np.array([1.,0.,0.]),axis,atol=1e-8,rtol=0)):
        raise ValueError("Inconsistent World X/robot transform")
    reports=[]
    search_started=time.perf_counter()
    # Scene is opened only for the search and restored even on cancellation/error.
    if stopped():
        return {"trajectory_x_search":True,"stopped":True,"groups":[],"product_world_x_m":current}
    with ExitStack() as stack:
        scene_context=scene_factory(reachability_dir,vertices,faces,base)
        if hasattr(scene_context,"progress_callback"):
            scene_context.progress_callback=log
        scene=stack.enter_context(scene_context)
        if production and getattr(scene,"python_env",None) is not None:
            from functools import partial
            analyse=partial(analyse,ros_python_environment=scene.python_env)
        pool=None
        parallel_attempted=False
        log(f"[AT3] Planning runtime verified: {getattr(scene,'runtime_mode','test')}")
        groups=ordered_groups(records)
        if confirmed_only:
            log(f"[AT2] Sequential validation: {len(groups)} groups at their confirmed World X.")
        for key,rows in groups.items():
            if stopped(): break
            from core.confirmed_world_x import confirmed_x
            start_x=confirmed_x(rows,current)
            group_kwargs=dict(kwargs)
            atx_bounds=None
            # A manually confirmed area (or strict side slot) is a fixed
            # conveyor contract, also during AT3 reanalysis.
            fixed_area=any("_atx_selected_start_x_m" in r or "_atx_side_corridor_mm" in r or r.get("_atx_calculated_speed") is True for r in rows)
            if confirmed_only or fixed_area:
                from core.atx_route_draft import group_speed_bounds
                from core.trajectory_reachability import _unit_scale_to_meters
                atx_bounds=group_speed_bounds(rows,kwargs.get("fixed_x_min_paint_speed_mm_s",20.) or 20.,
                    kwargs.get("fixed_x_paint_speed_mm_s",350.) or 350.,start_x=start_x,
                    conveyor_mm_s=float(context.get("motion",{}).get("workspace_conveyor_speed_mm_s",0.)),
                    source_mm_factor=_unit_scale_to_meters(source_unit)*1000.)
                if atx_bounds is not None:
                    low,high=atx_bounds
                    group_kwargs.update(fixed_x_min_paint_speed_mm_s=low,fixed_x_paint_speed_mm_s=high)
                    if confirmed_only and np.isclose(low,high,atol=1e-9,rtol=0) and all(
                            r.get("_atx_curvature_surface") is True and r.get("_atx_calculated_speed") is True
                            and r.get("surface_point_source")=="PICKED_SURFACE"
                            and not r.get("_hole_route") and r.get("_atx_side_source_group") is None
                            for r in rows):
                        group_kwargs["exterior_adaptive_cap_mm_s"]=min(350.,float(kwargs.get("fixed_x_paint_speed_mm_s") or 350.))
                    if np.isclose(low,high,atol=1e-9,rtol=0):
                        if all("_atx_window_s" in r for r in rows):
                            first=rows[0]; window=float(first["_atx_window_s"])
                            length=float(first["_atx_target_speed_mm_s"])*float(first["_atx_painting_time_s"])
                            log(f"[AT2 TIMING] ATX X={start_x:.6f}..{first['_atx_end_x_m']:.6f} m; "
                                f"window={window:.6f}s; length={length:.6f} mm; exact cruise={low:.6f} mm/s.")
                        else:
                            log(f"[AT2] ATX exact cruise {low:.6f} mm/s.")
                    else:
                        log(f"[AT2] ATX preferred {high:.3f} mm/s; permitted window-compatible cruise {low:.3f}–{high:.3f} mm/s. Full preflight required.")
            if confirmed_only or fixed_area:
                candidates,note=[start_x],"Confirmed X only; no alternative search."
            else:
                candidates,note=archive_positions(key,rows,robot_name=robot_name,**context)
                if any("_standard_confirmed_world_x_m" in r for r in rows):
                    displaced=dict(context,world_product=context["world_product"].copy())
                    displaced["world_product"][0,3]=start_x
                    candidates,note=archive_positions(key,rows,robot_name=robot_name,**displaced)
                    note="Confirmed X first. "+note
            label=f"{key[0]} group {key[2]}"
            log(f"[AT3] {label}: {len(rows)} waypoints; {note}")
            report=dict(group_id=key[2],kind=key[0],archive_id=key[1],waypoints=len(rows),
                        candidate_count=len(candidates),note=note,attempts=[],selected_x_m=None,confirmed_x_m=start_x)
            reports.append(report)
            if len(rows)<2:
                report["note"]+=" Fewer than two source waypoints."
                continue
            # Side-only moving preflight: a stationary test can reject a
            # source knot that is reachable at its actual conveyor station.
            # This is explicitly not a stationary plan or a dense dynamics
            # certificate. AT4 must independently validate the entire curve.
            if production and confirmed_only and isinstance(scene,SceneSession):
                # Keep the editor process independent of the ROS/numerics
                # interpreter. The scene worker independently rechecks all
                # provenance and input limits before solving.
                STATUS="MOVING_SIDE_POSE_PREFLIGHT"
                if (4<=len(rows)<=2048 and rows[0].get("_atx_side_source_group") is not None
                        and all(r.get("_atx_side_source_group")==rows[0]["_atx_side_source_group"]
                                and r.get("_atx_side_baseline_first") is True
                                and r.get("_atx_calculated_speed") is True
                                and r.get("spray_on",True) and int(r.get("_repeat_count",1))==1
                                and not r.get("_hole_route") and r.get("surface_point_source") in
                                ("PICKED_SURFACE","SIDE_SPRAY_ON_CONNECTOR") for r in rows)
                        and len({(r.get("group_id"),r.get("stroke_id")) for r in rows})==1):
                    from core.trajectory_reachability import _unit_scale_to_meters
                    from core.trajectory_4 import at4_source_records
                    target=base.copy();target[:3,3]+=axis*(start_x-current)
                    motion=context["motion"]
                    settings=dict(conveyor=float(motion["workspace_conveyor_speed_mm_s"])/1000.,
                        current_x=current,axis=axis,x_min=motion["workspace_x_min_m"],
                        x_max=motion["workspace_x_max_m"],
                        paint_speed=float(kwargs.get("fixed_x_paint_speed_mm_s") or 350.)/1000.,
                        atx_min_speed=float(kwargs.get("fixed_x_min_paint_speed_mm_s") or 20.)/1000.,
                        nominal_mm=float(kwargs["working_distance_mm"]),scale=_unit_scale_to_meters(source_unit))
                    started=time.perf_counter()
                    log(f"[AT2 MOVING SIDE] {label}: checking {len(rows)} original targets at scheduled X; no stationary export.")
                    scene.place(target)
                    try:
                        plan=scene.moving_side(dict(rows=at4_source_records(rows),settings=settings,x=start_x,
                            transform=target,robot=robot_name,tilt=float(kwargs.get("fixed_x_max_tilt_deg",10.)),
                            roll=float(kwargs.get("orientation_limit_deg",180.))),stopped)
                        scene.verify()
                        if stopped():break
                        if plan.get("status")!=STATUS or plan.get("robot")!=robot_name:
                            raise RuntimeError("Invalid moving side preflight response")
                        report["selected_x_m"]=start_x
                        report["preflight_scope"]=STATUS
                        report["atx_target_speed_mm_s"]=plan["atx_target_speed_mm_s"]
                        if retain_jobs:
                            corrected=copy.deepcopy(rows)
                            for r in corrected:
                                r["_reachability_status"]="ORIGINAL_REACHABLE"
                                r["_fixed_x_dynamic_status"]=STATUS
                            report["validated_job"]=dict(records=corrected,plan=plan,
                                robot_product_transform=target.tolist(),source_records=copy.deepcopy(rows),
                                approved_tilt_deg=float(kwargs.get("fixed_x_max_tilt_deg",10.)))
                        reason=None
                        log("[AT2 MOVING SIDE] All original poses passed live station checks; AT4 continuous dynamics required.")
                    except RuntimeError as exc:
                        scene.verify()
                        reason=str(exc)
                        log(f"[AT2 MOVING SIDE] {reason}")
                    report["attempts"].append(dict(x_m=start_x,passed=reason is None,
                        pass_count=len(rows) if reason is None else 0,reason=reason,
                        elapsed_s=time.perf_counter()-started,analysis_s=time.perf_counter()-started,
                        scene_s=0.,early_rejected=False))
                    continue
            remaining=list(candidates)
            while remaining:
                x=remaining.pop(0)
                if stopped(): break
                target=base.copy(); target[:3,3]+=axis*(x-current)
                log(f"[AT3] {label}: full AT2 at World X={x:.6f} m")
                attempt_started=time.perf_counter()
                scene.place(target)
                placed=time.perf_counter()
                result=analyse(copy.deepcopy(rows),product_transform,source_unit,reachability_dir,
                    robot_product_transform=target,product_world_x_m=x,
                    world_x_robot_direction=axis,progress_callback=progress_callback,
                    stop_event=stop_event,**group_kwargs,
                    **({"at3_complete_only":True} if production and not confirmed_only else {}))
                analysed=time.perf_counter()
                scene.verify()
                verified=time.perf_counter()
                if stopped() or result.get("stopped"): break
                passed=complete_result(result,len(rows),x,rows,robot_name)
                job_rows=rows
                certified_speed=None
                if passed and atx_bounds is not None:
                    from core.atx_route_draft import retime_group_records
                    low,high=atx_bounds
                    plan=result["painting_plan"]
                    try:
                        speeds=np.asarray([section["painting_speed_mm_s"] for section in plan["sections"]],float)
                        if not np.allclose(plan.get("at2_speed_range_mm_s",[]),[low,high],rtol=0,atol=1e-7):
                            raise ValueError("AT2 speed search policy does not match the ATX window.")
                        if (not np.isfinite(speeds).all() or np.any(speeds<low-1e-7)
                                or np.any(speeds>high+1e-7)):
                            raise ValueError("AT2 returned cruise outside the ATX window.")
                        # All source strokes must use one certified cruise for
                        # the group. If the adaptive search chose different
                        # speeds, revalidate together at the lowest candidate.
                        certified_speed=float(speeds.min())
                        if not np.allclose(speeds,certified_speed,rtol=0,atol=1e-7):
                            log(f"[AT2] Different stroke cruises; rechecking whole group at {certified_speed:.3f} mm/s.")
                            exact=dict(group_kwargs,fixed_x_min_paint_speed_mm_s=certified_speed,
                                       fixed_x_paint_speed_mm_s=certified_speed)
                            result=analyse(copy.deepcopy(rows),product_transform,source_unit,reachability_dir,
                                robot_product_transform=target,product_world_x_m=x,
                                world_x_robot_direction=axis,progress_callback=progress_callback,
                                stop_event=stop_event,**exact)
                            analysed=time.perf_counter()
                            scene.verify()
                            verified=time.perf_counter()
                            if stopped() or result.get("stopped"): break
                            if not complete_result(result,len(rows),x,rows,robot_name):
                                raise ValueError("Common ATX cruise was not certified: "+str(result.get("painting_plan_error")))
                            plan=result["painting_plan"]
                            if (not np.allclose(plan.get("at2_speed_range_mm_s",[]),[certified_speed,certified_speed],rtol=0,atol=1e-7)
                                or not all(np.isclose(s["painting_speed_mm_s"],certified_speed,rtol=0,atol=1e-7)
                                       for s in plan["sections"])):
                                raise ValueError("AT2 did not certify the exact common cruise.")
                        job_rows=retime_group_records(rows,certified_speed,atx_bounds)
                        if any(r.get("_atx_side_baseline_first") for r in rows):
                            from core.atx_side_baseline import audit_baseline_trace
                            from core.trajectory_reachability import _unit_scale_to_meters
                            from scipy.spatial.transform import Rotation
                            scale=_unit_scale_to_meters(source_unit)*1000.
                            audit_baseline_trace(rows,
                                np.asarray([r["product_position_source_units"] for r in result["results"]],float)*scale,
                                Rotation.from_quat([r["product_quaternion_xyzw"] for r in result["results"]]).as_matrix()[:,:,2],scale)
                        if rows[0].get("_atx_side_source_group") is not None and "_atx_window_s" in rows[0]:
                            status=rows[0].get("_atx_side_baseline_status","LEGACY_SIDE_SLOT")
                            stationary=sum(float((d.get("timing") or {}).get("duration_s",0.)) for d in plan["sections"])
                            log(f"[AT2 SIDE TIMING] {status}: moving paint slot {rows[0]['_atx_window_s']:.3f}s; "
                                f"stationary dynamic preflight {stationary:.3f}s (may include stationary ramps). "
                                "Actual moving duration and lead/transfer budget require AT4 certification.")
                        # Record the selected cruise separately from the search
                        # range. AT4 checks both the range and every section.
                        plan["atx_certified_speed_mm_s"]=certified_speed
                        if any((s.get("timing") or {}).get("profile")=="SIDE_ADAPTIVE_WINDOW_C2" for s in plan["sections"]):
                            log(f"[AT2] Certified adaptive side profile; nominal ATX average {certified_speed:.3f} mm/s; selected X unchanged.")
                        elif any((s.get("timing") or {}).get("profile")=="EXTERIOR_ADAPTIVE_WINDOW_C2" for s in plan["sections"]):
                            log(f"[AT2] Certified adaptive exterior profile; nominal ATX average {certified_speed:.3f} mm/s; selected X and duration unchanged.")
                        else:
                            log(f"[AT2] Certified ATX cruise {certified_speed:.3f} mm/s (preferred {high:.3f}); selected X unchanged.")
                    except (ValueError,TypeError,KeyError) as exc:
                        passed=False
                        result["painting_plan_error"]=str(exc)
                attempt=dict(x_m=x,passed=passed,pass_count=int(result.get("pass_count",0)),
                             elapsed_s=verified-attempt_started,analysis_s=analysed-placed,
                             scene_s=(placed-attempt_started)+(verified-analysed),
                             early_rejected=bool(result.get("at3_rejected")),
                             reason=result.get("painting_plan_error") or
                             (None if passed else "Not all original continuous strokes passed full joint preflight"))
                report["attempts"].append(attempt)
                log(f"[AT3] {label}: {x:.6f} m: {'FULL PREFLIGHT PASSED' if passed else attempt['reason']}")
                log(f"[AT3 TIMING] total={attempt['elapsed_s']:.3f}s; "
                    f"AT2={attempt['analysis_s']:.3f}s; scene={attempt['scene_s']:.3f}s")
                if passed:
                    report["selected_x_m"]=x
                    if certified_speed is not None:report["certified_atx_speed_mm_s"]=certified_speed
                    if retain_jobs:
                        from core.confirmed_world_x import group_records
                        report["validated_job"]=dict(records=group_records(job_rows,result),
                            plan=result["painting_plan"],robot_product_transform=target.tolist(),
                            source_records=copy.deepcopy(job_rows), approved_tilt_deg=float(kwargs.get("fixed_x_max_tilt_deg",10.)))
                    break
                if len(report["attempts"])==1 and len(remaining)>1 and production and robot_name=="robot1" and not stopped():
                    remaining = _rank_alternatives(
                        scene, rows, source_unit, base, remaining, current, axis,
                        result, report, stopped, log)
                    # Only the dedicated hardware-free runtime can be cloned.
                    # Fake-hardware or custom injected scenes stay sequential.
                    if (len(remaining)>1 and getattr(scene,"runtime_mode",None)=="hardware_free"
                            and isinstance(scene,SceneSession) and not stopped()):
                        from core.at3_parallel import Pool, same_context, worker_count
                        if worker_count()>=2:
                            try:
                                worker_context=scene.parallel_context()
                                if not parallel_attempted:
                                    parallel_attempted=True
                                    pool=Pool(reachability_dir,vertices,faces,base,worker_context,log,stopped)
                                    stack.callback(pool.close)
                                if pool is not None and len(pool.workers)>=2 and not stopped():
                                    request=dict(records=rows,product_transform=product_transform,
                                        source_unit=source_unit,axis=axis,current=current,
                                        kwargs=kwargs,context=worker_context)
                                    winner,untested,attempts=pool.scan(remaining,request)
                                    report["parallel_attempts"]=attempts
                                    if stopped():break
                                    # Recheck the authoritative scene/model before
                                    # counting any isolated result (including failures).
                                    if not same_context(scene.parallel_context(),worker_context):
                                        log("[AT3 PARALLEL] Primary context changed; retry candidates sequentially.")
                                    elif winner is not None:
                                        log(f"[AT3 PARALLEL] Confirming provisional X={winner:.6f} m in original MoveIt.")
                                        # Never accept a worker-only PASS. If primary
                                        # confirmation fails, all other Xs are still available.
                                        remaining=[winner,*[x for x in remaining if x!=winner]]
                                    else:
                                        report["attempts"].extend(attempts)
                                        remaining=untested
                            except (OSError,ValueError,TypeError,KeyError,RuntimeError) as exc:
                                log(f"[AT3 PARALLEL] Unavailable: {exc}; original sequential analysis retained.")
                        else:
                            log("[AT3 PARALLEL] Worker count below 2; sequential analysis.")
            log(f"[AT3 TIMING] {label}: {len(report['attempts'])}/{len(candidates)} full analysis attempts; "
                f"{sum(a['elapsed_s'] for a in report['attempts']):.3f}s in scene/AT2")
    log(f"[AT3 TIMING] Search including scene restoration: {time.perf_counter()-search_started:.3f}s")
    return {"trajectory_x_search":True,"stopped":stopped(),"groups":reports,
            "product_world_x_m":current}


class SceneSession:
    """Persistent ROS helper; verified hardware-free or fake-hardware planning only."""
    def __init__(self, reachability_dir, vertices, faces, base, *, progress_callback=None):
        self.directory=Path(reachability_dir)
        self.progress_callback=progress_callback or print
        self.python_env=None
        self.vertices=vertices; self.faces=faces; self.base=base
        self.process=None

    def __enter__(self):
        from core.robot1_reachability_runtime import Robot1ReachabilityRuntime
        self.temp=tempfile.TemporaryDirectory(prefix="at3_scene_")
        try:
            mesh=Path(self.temp.name)/"mesh.npz"
            np.savez(mesh,vertices=self.vertices,faces=self.faces,base=self.base)
            runtime=Robot1ReachabilityRuntime(self.directory.parent)
            if os.environ.get("OPENARMX_ANALYSIS_ROBOT") in ("robot2","robot3"):
                # The isolated parent selected and probed this interpreter.
                self.python_env=(sys.executable,os.environ.copy())
            else:
                from core.robot3_stationary import stationary_environment
                self.python_env=stationary_environment(runtime,self.directory,self.progress_callback,stage="AT2/AT3",robot_name="robot1")
            python,env=self.python_env
            command=runtime.sourced_command([python,"-u",str(self.directory/"AT3_Scene.py"),str(mesh)])
            self.log=open(Path(self.temp.name)/"stderr.log","w+",encoding="utf-8")
            self.process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                stderr=self.log,env=env)
            self._stdout_buffer=b""
            self.runtime_mode=self._response().get("mode")
            return self
        except BaseException:
            # No scene placement command has been issued yet.
            if self.process is not None:
                self.process.stdin.close()
                try: self.process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    self.process.kill(); self.process.wait()
                self.process.stdout.close()
            if hasattr(self,"log"): self.log.close()
            self.temp.cleanup()
            raise

    def _response(self, timeout=90.):
        # Read raw bytes and parse only complete protocol lines. ROS logs
        # may include non-ASCII text, and TextIOWrapper can buffer multiple
        # lines while selectors sees no new bytes on the underlying pipe.
        prefix=b"AT3_SCENE_JSON="
        with selectors.DefaultSelector() as sel:
            sel.register(self.process.stdout,selectors.EVENT_READ)
            deadline=time.monotonic()+timeout
            while time.monotonic()<deadline:
                while b"\n" in self._stdout_buffer:
                    line,self._stdout_buffer=self._stdout_buffer.split(b"\n",1)
                    if not line.startswith(prefix):
                        continue
                    try:
                        data=json.loads(line[len(prefix):].decode("utf-8"))
                    except UnicodeDecodeError as exc:
                        raise RuntimeError("Invalid UTF-8 in AT3 scene response") from exc
                    if not data.get("ok"):
                        raise RuntimeError(data.get("error","Scene verification failed"))
                    return data
                if not sel.select(min(1.,max(0.,deadline-time.monotonic()))): continue
                chunk=os.read(self.process.stdout.fileno(),65536)
                if not chunk: break
                self._stdout_buffer+=chunk
        raise RuntimeError("AT3 scene helper did not respond; verify simulator scene before continuing.")

    def _send(self, data, timeout=90.):
        from core.robot3_stationary import json_default
        self.process.stdin.write((json.dumps(data,allow_nan=False,default=json_default)+"\n").encode("utf-8"))
        self.process.stdin.flush()
        return self._response(timeout)

    def moving_side(self, request, stopped):
        marker=Path(self.temp.name)/"moving_side_stop"
        marker.unlink(missing_ok=True)
        done=threading.Event()
        def watch():
            while not done.wait(.1):
                if stopped():
                    marker.touch()
                    return
        worker=threading.Thread(target=watch,daemon=True)
        worker.start()
        try:
            return self._send(dict(request,action="moving_side_preflight",stop_marker=str(marker)),
                              timeout=1800.)["plan"]
        finally:
            done.set();worker.join()
            marker.unlink(missing_ok=True)

    def parallel_context(self):
        return self._send({"action":"parallel_context"})["context"]

    def ranking_context(self):
        return self._send({"action":"ranking_context"})

    def place(self, matrix):
        self._send({"action":"place","matrix":matrix.tolist()})

    def verify(self):
        self._send({"action":"verify"})

    def __exit__(self, *_):
        try:
            if self.process is not None:
                try:
                    if self.process.poll() is None:
                        self._send({"action":"restore"})
                finally:
                    self.process.stdin.close()
                    try:
                        code=self.process.wait(timeout=90)
                    except subprocess.TimeoutExpired:
                        self.process.kill(); self.process.wait()
                        raise RuntimeError("AT3 scene restoration was not verified; restart/check simulation before continuing.")
                    self.process.stdout.close()
                    if code:
                        raise RuntimeError("AT3 scene helper failed; verify simulator scene before continuing.")
        finally:
            if hasattr(self,"log"): self.log.close()
            self.temp.cleanup()
