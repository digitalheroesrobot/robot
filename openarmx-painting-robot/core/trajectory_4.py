"""AT4 subprocess and CSV publication. No legacy executable sidecars."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import zipfile
from datetime import datetime, timezone
import numpy as np



def save_failure_bundle(root, destination=None):
    """Private local diagnostic archive; never upload or include executables."""
    root=Path(root)
    destination=Path(destination) if destination is not None else Path.home()/".cache"/"openarmx"/"at4_failures"
    destination.mkdir(mode=0o700,parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    fd,tmp=tempfile.mkstemp(prefix=f"at4_failure_{stamp}_",suffix=".zip.part",dir=destination)
    os.close(fd)
    path=Path(tmp).with_suffix("")
    try:
        with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as archive:
            for name in ("request.json","kinematic_model.json","trace.log"):
                file=root/name
                if file.is_file(): archive.write(file,name)
            archive.writestr("README.txt",
                "AT4 numerical diagnostics ONLY; not an executable motion plan.\n"
                "Contains selected source and AT2 pose/joint data, conveyor settings, and, if acquired,\n"
                "the live robot kinematic description and limits. May contain proprietary robot/workpiece data.\n"
                "No CAD mesh or planning scene is included. Share only with authorized recipients.\n"
                "No collision or controller certification is possible from this archive alone.\n")
        os.replace(tmp,path)
        return path
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def at4_source_records(records):
    """Keep side-route provenance and corridor across the subprocess boundary."""
    fields=("nozzle_point_product","quaternion_product_xyzw","surface_point_product",
        "surface_point_source","_hole_route","_repeat_count","spray_on","face_index",
        "_atx_target_speed_mm_s","_atx_end_x_m","_atx_window_s","_atx_painting_time_s",
        "_atx_single_station")
    side_fields=("group_id","stroke_id","_atx_side_source_group","_atx_side_baseline_world_x_m",
                 "_atx_side_corridor_mm","_atx_calculated_speed",
                 "_atx_side_baseline_first","_atx_side_area_start_x_m","_atx_side_area_end_x_m",
                 "_atx_side_baseline_status","_atx_side_fixed_baseline",
                 "_atx_side_original_anchor_ids","_atx_side_original_nozzle_mm",
                 "_atx_side_original_surface_mm","_atx_side_original_face","_atx_side_gap_connector")
    if any("_atx_side_source_group" in r for r in records):
        fields+=side_fields
    if any(r.get("_atx_curvature_surface") is True for r in records):
        fields+=("_atx_curvature_surface","_atx_calculated_speed")
    return [{k:r[k] for k in fields if k in r} for r in records]


def run_at4(groups, vertices, faces, base, settings, reachability_dir, *,
            stop_event=None, progress_callback=None, robot_name="robot1"):
    from core.robot1_reachability_runtime import Robot1ReachabilityRuntime
    log=progress_callback or (lambda _:None)
    if not groups or any(not g.get("validated_job",{}).get("source_records") for g in groups):
        raise ValueError("Run complete confirmed-X AT2 or AT3 again to capture original surface constraints.")
    if robot_name not in ("robot1","robot2","robot3") or any(g["validated_job"]["plan"].get("robot")!=robot_name for g in groups):
        raise ValueError("AT4 stationary plan belongs to a different robot.")
    if stop_event is not None and stop_event.is_set(): raise RuntimeError("AT4 cancelled")
    directory=Path(reachability_dir)
    with tempfile.TemporaryDirectory(prefix="openarmx_at4_") as tmp:
        root=Path(tmp)
        np.savez(root/"mesh.npz",vertices=vertices,faces=faces,base=base)
        def encode(value):
            if isinstance(value,np.ndarray): return value.tolist()
            if isinstance(value,np.generic): return value.item()
            raise TypeError(f"Unsupported AT4 source metadata: {type(value).__name__}")
        # Only serialize fields consumed by the new planner, not VTK/UI objects.
        jobs=[]
        for g in groups:
            j=g["validated_job"]
            source=at4_source_records(j["source_records"])
            jobs.append(dict(group_id=g["group_id"],selected_x_m=g["selected_x_m"],
                 validated_job=dict(source_records=source,plan=j["plan"],
                     approved_tilt_deg=j["approved_tilt_deg"],robot_product_transform=j["robot_product_transform"])))
        (root/"request.json").write_text(json.dumps(dict(groups=jobs,settings=settings,robot_name=robot_name),default=encode,allow_nan=False),encoding="utf-8")
        scripts=[str(directory/"AT4_Simulation.py"),str(root)]
        if robot_name in ("robot2","robot3"): scripts.insert(0,str(directory/f"{robot_name.capitalize()}_Analysis.py"))
        from core.robot3_stationary import stationary_environment
        runtime=Robot1ReachabilityRuntime(directory.parent)
        python,env=stationary_environment(runtime,directory,log,stage="AT4",robot_name=robot_name)
        if stop_event is not None and stop_event.is_set(): raise RuntimeError("AT4 cancelled")
        command=runtime.sourced_command([python,"-u",*scripts])
        done=threading.Event()
        def watch():
            while not done.wait(.1):
                if stop_event is not None and stop_event.is_set():
                    (root/"stop").touch()
                    return
        with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,encoding="utf-8",errors="replace",bufsize=1,env=env) as process:
            thread=threading.Thread(target=watch,daemon=True); thread.start()
            last=""
            try:
                with (root/"trace.log").open("w",encoding="utf-8") as trace:
                    for line in process.stdout:
                        trace.write(line)
                        last=line.strip()
                        log(last)
                code=process.wait()
            finally:
                done.set(); thread.join()
        if stop_event is not None and stop_event.is_set(): raise RuntimeError("AT4 cancelled")
        if code!=0 or not (root/"result.json").exists():
            reason=last or "AT4 simulation failed; check the ROS simulation scene"
            try:
                bundle=save_failure_bundle(root)
                diagnostic=f"\nAT4 diagnostic archive: {bundle}\nLocal numerical replay data; no execution file. Share only if authorized."
                log(diagnostic)
            except OSError as exc:
                diagnostic=f"\nCould not save AT4 diagnostics: {exc}"
            # Put the archive location FIRST so it remains visible even in
            # error displays that truncate a long rejection message.
            raise RuntimeError(diagnostic.strip()+"\n"+reason)
        phases=json.loads((root/"result.json").read_text())
        if (not isinstance(phases,list) or not phases or any(
                p.get("phase")!="PAINT" or p.get("validation_scope")!="PAINT_ONLY_SIMULATION"
                or p.get("execution_preflight_required") is not True for p in phases)):
            raise RuntimeError("AT4 did not produce a painting-only validation result; no export. Update and restart the Control Station.")
        result=dict(phases=phases,csv=(root/"result.csv").read_bytes(),robot_name=robot_name)
        log("[AT4 EXPORT] Preparing matched compensated CSV and joint JSON")
        result["_export_payload"]=build_at4_export_payload(result)
        if stop_event is not None and stop_event.is_set(): raise RuntimeError("AT4 cancelled")
        return result


def save_at4_csv(path, data):
    path=Path(path)
    if any(Path(str(path)+suffix).exists() for suffix in (".plan.json",".joints.json")):
        raise ValueError("Select a new filename without a controller companion")
    fd,tmp=tempfile.mkstemp(prefix=".at4-",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as f: f.write(data)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)



AT4_WAYPOINT_COLUMNS = ("t", "world_x_m", "x", "y", "z", "qx", "qy", "qz", "qw", "group_id")


def compensated_export_rows(result):
    """Convert the certified diagnostic samples without re-solving or resampling.

    These are independent spray-on samples, in robot base coordinates (metres).
    The matching convenience joint JSON keeps the existing group/velocity/joints
    shape, plus the exact common clock and explicit simulation-only scope.
    """
    import csv
    import io
    from decimal import Decimal
    phases = result["phases"]
    if not isinstance(phases, list) or not phases:
        raise ValueError("No complete AT4 painting validation")
    expected = {}
    for p in phases:
        gid = str(p["group"])
        bounds = np.asarray([p["start_s"], p["end_s"], p["start_x_m"], p["end_x_m"],
                             p["target_mm_s"]], dtype=float)
        if (gid in expected or p.get("phase") != "PAINT"
                or p.get("validation_scope") != "PAINT_ONLY_SIMULATION"
                or p.get("execution_preflight_required") is not True
                or not np.isfinite(bounds).all() or bounds[1] <= bounds[0]
                or bounds[3] <= bounds[2] or not 0 < bounds[4] <= 350):
            raise ValueError("Invalid or incomplete AT4 painting group")
        expected[gid] = p

    source = csv.DictReader(io.StringIO(result["csv"].decode("utf-8")))
    pose_fields = ("robot_tcp_x_m", "robot_tcp_y_m", "robot_tcp_z_m", "qx", "qy", "qz", "qw")
    joint_fields = tuple(f"joint{i}_rad" for i in range(1, 8))
    required = {"at4_time_s", "product_world_x_m", "surface_group_id", "stroke_id",
                "phase", "spray_on", "conveyor_mm_s", "target_paint_mm_s",
                "validation_scope", "execution_preflight_required", *pose_fields, *joint_fields}
    if (not required.issubset(source.fieldnames or [])
            or len(set(source.fieldnames)) != len(source.fieldnames)):
        raise ValueError("Missing or duplicate AT4 diagnostic CSV columns")
    rows, groups = [], {}
    expected_order = list(expected)
    first_conveyor = None
    previous_time = -float("inf")
    previous_group = None
    for row in source:
        gid = row["surface_group_id"]
        p = expected.get(gid)
        if (p is None or row["phase"] != "PAINT" or row["spray_on"] != "1"
                or row["validation_scope"] != "PAINT_ONLY_SIMULATION"
                or row["execution_preflight_required"] != "1"
                or row["stroke_id"] != str(p["stroke"])):
            raise ValueError("AT4 export contains an unvalidated or unexpected sample")
        t, world_x, conveyor, speed, *values = map(float,
            [row["at4_time_s"], row["product_world_x_m"], row["conveyor_mm_s"],
             row["target_paint_mm_s"], *(row[k] for k in (*pose_fields, *joint_fields))])
        if (not np.isfinite([t, world_x, conveyor, speed, *values]).all()
                or conveyor <= 0 or not np.isclose(speed, p["target_mm_s"], atol=1e-7, rtol=0)
                or not np.isclose(np.linalg.norm(values[3:7]), 1., atol=1e-7, rtol=0)
                or not p["start_s"]-1e-10 <= t <= p["end_s"]+1e-10
                or not np.isclose(world_x, p["start_x_m"]+(t-p["start_s"])*conveyor/1000.,
                                  atol=2e-9, rtol=0)
                or t < previous_time-1e-10):
            raise ValueError("AT4 sample timing, position or pose does not match the certified result")
        if first_conveyor is None:
            first_conveyor = conveyor
        elif not np.isclose(conveyor, first_conveyor, atol=1e-9, rtol=0):
            raise ValueError("AT4 conveyor speed changed within the export")
        if gid != previous_group:
            if gid in groups or gid != expected_order[len(groups)]:
                raise ValueError("AT4 painting group order changed")
            groups[gid] = dict(group_id=gid,
                velocity=format((Decimal(str(p["target_mm_s"]))/Decimal(1000)).normalize(), "f"),
                joints=[], time_s=[], world_x_m=[], validation_scope="PAINT_ONLY_SIMULATION",
                execution_preflight_required=True, executable=False)
        group = groups[gid]
        robot=result.get("robot_name","robot1")
        if robot in ("robot2","robot3"):
            group.update(robot_name=robot,joint_names=[f"openarmx_{robot}_left_joint{i}" for i in range(1,8)])
        if group["time_s"] and t <= group["time_s"][-1]:
            raise ValueError("AT4 sample times must increase within a painting group")
        group["joints"].append(values[7:])
        group["time_s"].append(t)
        group["world_x_m"].append(world_x)
        rows.append([row["at4_time_s"], row["product_world_x_m"],
                     *(row[k] for k in pose_fields), gid])
        previous_time, previous_group = t, gid
    if list(groups) != list(expected):
        raise ValueError("AT4 export is missing a validated painting group")
    for gid, group in groups.items():
        p = expected[gid]
        times, xs = group["time_s"], group["world_x_m"]
        if (len(times) < 2 or not np.allclose([times[0], times[-1]],
                [p["start_s"], p["end_s"]], atol=1e-9, rtol=0)
                or not np.allclose([xs[0], xs[-1]],
                [p["start_x_m"], p["end_x_m"]], atol=2e-9, rtol=0)):
            raise ValueError(f"Group {gid}: missing AT4 painting endpoints")
    return rows, list(groups.values())


def build_at4_export_payload(result):
    """Serialize the paired export in the analysis worker, not on the UI thread."""
    import csv
    import io
    rows, groups = compensated_export_rows(result)
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(AT4_WAYPOINT_COLUMNS)
    writer.writerows(rows)
    return (stream.getvalue().encode("utf-8"),
            json.dumps(groups, allow_nan=False, indent=2).encode("utf-8"),
            result["csv"])


def save_at4_exports(path, result):
    """Publish one matched CSV/joint-JSON pair and the original analysis CSV.

    Never replace an existing file or generate a controller .plan.json:
    AT4 used the simulation envelope and did not validate transfers.
    """
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise ValueError("Select a CSV filename")
    joint_path = Path(str(path)+".joints.json")
    analysis_path = path.with_name(path.stem+"_analysis.csv")
    targets = (path, joint_path, analysis_path)
    reserved = (*targets, Path(str(path)+".plan.json"),
                Path(str(analysis_path)+".plan.json"), Path(str(analysis_path)+".joints.json"))
    if any(p.exists() or p.is_symlink() for p in reserved):
        raise ValueError("Choose a new export filename; existing CSV or JSON files will not be overwritten")
    payload = result.get("_export_payload")
    if payload is None:
        payload = build_at4_export_payload(result)
    # Write all files first, then publish with exclusive creation. Roll back
    # this batch if another process creates a destination or a write fails.
    published = []
    with tempfile.TemporaryDirectory(prefix=".at4-export-", dir=path.parent) as temp:
        stage = Path(temp)
        csv_tmp, joint_tmp, diagnostic_tmp = (stage/p.name for p in targets)
        for dest, data in zip((csv_tmp, joint_tmp, diagnostic_tmp), payload):
            dest.write_bytes(data)
        try:
            for src, dest in zip((joint_tmp, diagnostic_tmp, csv_tmp),
                                 (joint_path, analysis_path, path)):
                os.link(src, dest)
                published.append(dest)
        except BaseException:
            for dest in published:
                dest.unlink(missing_ok=True)
            raise
    return path, joint_path, analysis_path
