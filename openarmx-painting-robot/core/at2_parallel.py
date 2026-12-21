"""Parallel *confirmed-X* AT2 groups using disposable, isolated MoveIt runtimes.

AT3 candidate racing is deliberately not used: every AT2 group gets the entire
original recovery/validation pipeline, and all groups are collected in order.
"""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import copy
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

from core.at3_parallel import Worker, atomic_json, isolated_command, isolated_env, same_context


def available_memory():
    """Best-effort host/cgroup memory headroom; unknown means CPU cap only."""
    limits=[]
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                limits.append(int(line.split()[1])*1024)
                break
    except (OSError,ValueError,IndexError):
        pass
    try:
        cap=Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if cap!="max":
            limits.append(max(0,int(cap)-int(Path("/sys/fs/cgroup/memory.current").read_text())))
    except (OSError,ValueError):
        pass
    return min(limits) if limits else None


def worker_count(groups):
    cpu=len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else (os.cpu_count() or 1)
    try: requested=int(os.environ.get("OPENARMX_AT2_WORKERS","2"))
    except ValueError: requested=2
    memory=available_memory()
    # Reserve 2 GiB for the primary GUI/planner, then budget 2 GiB/worker.
    memory_cap=4 if memory is None else max(0,int(memory//(2*1024**3))-1)
    return max(0,min(4,requested,cpu//2,groups,memory_cap))


class VerifiedReports(dict):
    """Primary context attached only internally for a final freshness check."""
    def __init__(self, context):
        super().__init__()
        self.context=context


class GroupWorker(Worker):
    """Reuse AT3's namespace, request identity, cancellation and teardown."""
    def start(self,stopped):
        with self.log_path.open("w",encoding="utf-8") as output:
            env=isolated_env(self.directory,self.number)
            self.process=subprocess.Popen(isolated_command(Path(__file__).with_name("at2_worker.py"),self.directory),
                env=env,stdout=output,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                start_new_session=True,close_fds=True)
        try:
            data=self.response(self.directory/"ready.json",stopped,90.)
            if not data.get("ok"):
                raise RuntimeError(data.get("error","Worker startup rejected"))
            self.log(f"[AT2 WORKER {self.number}] Isolated MoveIt runtime and matching scene verified.")
            return True
        except Exception as exc:
            self.log(f"[AT2 WORKER {self.number}] Startup unavailable: {exc}")
            self.close(force=True)
            return False


class GroupPool:
    def __init__(self,directory,vertices,faces,base,context,log,stopped,count):
        self.workers=[]
        self.temp=None
        if count<2 or sys.platform!="linux" or any(not shutil.which(x) for x in ("unshare","ip","mount")):
            return
        self.temp=tempfile.TemporaryDirectory(prefix="openarmx_at2_workers_")
        try:
            root=Path(self.temp.name)
            mesh=root/"mesh.npz"
            np.savez(mesh,vertices=vertices,faces=faces,base=base)
            config=dict(reachability_dir=str(Path(directory).resolve()),mesh=str(mesh),context=context)
            self.workers=[GroupWorker(root,n+1,config,log) for n in range(count)]
            all_workers=self.workers[:]
            with ThreadPoolExecutor(max_workers=count) as executor:
                futures=[executor.submit(w.start,stopped) for w in all_workers]
                ready=[w for w,f in zip(all_workers,futures) if f.result()]
            self.workers=ready
            if len(ready)<2:
                self.close()
        except BaseException:
            self.close()
            raise

    def close(self):
        for w in self.workers:
            w.close()
        self.workers=[]
        if self.temp is not None:
            self.temp.cleanup()
            self.temp=None


class LiveWorkerLog:
    """Incremental UTF-8 worker stdout; never participates in plan acceptance."""

    def __init__(self, path, prefix, log):
        self.path = Path(path)
        self.prefix = prefix
        self.log = log
        self.offset = self.path.stat().st_size if self.path.exists() else 0
        self.pending = b""
        self.skipped = 0

    def poll(self, final=False):
        # Read append-only bytes so a split UTF-8 character/line is not lost.
        # Limit the work and GUI messages per poll, even on verbose planners.
        try:
            with self.path.open("rb") as stream:
                stream.seek(self.offset)
                chunk = stream.read(256 * 1024)
                self.offset = stream.tell()
        except OSError:
            return False
        lines = (self.pending + chunk).split(b"\n")
        self.pending = lines.pop()
        more = len(chunk) == 256 * 1024
        if final and not more and self.pending:
            lines.append(self.pending)
            self.pending = b""
        for raw in lines:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            # Preserve stage, timing, solver, GPU, rejection and checkpoint
            # diagnostics, but avoid flooding the GUI with every pose tuple.
            if "waypoint " in line and "original x,y,z,qx,qy,qz,qw=" in line:
                self.skipped += 1
                continue
            self.log(self.prefix + line)
        if final and not more and self.skipped:
            self.log(self.prefix + f"{self.skipped} verbose waypoint pose lines omitted from live view.")
            self.skipped = 0
        return more


def run_workers(workers,jobs,stopped,log):
    """One request per worker at a time; missing jobs remain eligible for serial AT2."""
    if not workers or not jobs or stopped(): return {}
    pending=list(range(len(jobs)))
    active={}
    outcomes={}
    live_logs={}
    start=last=time.perf_counter()
    executor=ThreadPoolExecutor(max_workers=len(workers))
    def launch(worker):
        if pending and not stopped():
            i=pending.pop(0)
            x=jobs[i]["confirmed_x_m"]
            log(f"[AT2 WORKER {worker.number}] Group {jobs[i]['group_id']} at X={x:.6f} m started.")
            if hasattr(worker, "log_path"):
                prefix=f"[AT2 WORKER {worker.number} GROUP {jobs[i]['group_id']}] "
                try:
                    live_logs[worker]=LiveWorkerLog(worker.log_path,prefix,log)
                except OSError:
                    pass
            active[executor.submit(worker.analyse,x,jobs[i]["request"])]=(worker,i)
    try:
        for worker in workers:
            launch(worker)
        while active and not stopped():
            done,_=wait(active,timeout=.1,return_when=FIRST_COMPLETED)
            for worker,_ in active.values():
                if worker in live_logs:
                    live_logs[worker].poll()
            if time.perf_counter()-last>=10.:
                log(f"[AT2 PARALLEL] {len(active)} active; {len(pending)} queued; "
                    f"{len(outcomes)}/{len(jobs)} completed; {time.perf_counter()-start:.1f}s")
                last=time.perf_counter()
            for future in sorted(done,key=lambda f:active[f][1]):
                worker,i=active.pop(future)
                streamed=live_logs.pop(worker,None)
                if streamed is not None:
                    while streamed.poll(final=True):
                        pass
                try:
                    result=future.result()
                    if result.get("stopped"):
                        if not stopped(): launch(worker)
                        continue
                    if result.get("job_index")!=i or type(result.get("passed")) is not bool:
                        raise RuntimeError("Worker returned the wrong group or incomplete status")
                    outcomes[i]=result
                    if streamed is None:
                        for line in result.get("compute_logs",[])+result.get("diagnostic_logs",[]):
                            log(f"[AT2 WORKER {worker.number} GROUP {jobs[i]['group_id']}] {line}")
                    log(f"[AT2 WORKER {worker.number}] Group {jobs[i]['group_id']}: "
                        f"{'PASS' if result['passed'] else 'NOT FULLY VALIDATED'} in {result['elapsed_s']:.3f}s")
                    launch(worker)
                except Exception as exc:
                    log(f"[AT2 WORKER {worker.number}] Group {jobs[i]['group_id']}: {exc}; serial retry.")
                    outcomes.pop(i,None)
                    worker.close(force=True)
    finally:
        for worker,_ in active.values(): worker.cancel()
        _,unfinished=wait(active,timeout=8.)
        for future in unfinished:
            active[future][0].close(force=True)
        executor.shutdown(wait=True)
    return outcomes


def report_from_outcome(job,outcome,base,axis,current,kwargs,retain_jobs):
    """Repeat the original complete_result check in the parent, not just a PASS flag."""
    from core.trajectory_x_search import complete_result
    from core.confirmed_world_x import group_records
    rows=job["request"]["records"]
    x=job["confirmed_x_m"]
    result=outcome["result"]
    if (result.get("stopped") or result.get("input_count")!=len(rows)
            or result.get("product_world_x_m")!=x or result.get("at3_rejected")):
        raise ValueError("Incomplete or inconsistent worker AT2 result")
    passed=complete_result(result,len(rows),x,rows)
    if passed!=outcome["passed"]:
        raise ValueError("Worker complete-result check differs from parent")
    times=[float(outcome[k]) for k in ("elapsed_s","analysis_s","scene_s")]
    if not np.isfinite(times).all() or min(times)<0:
        raise ValueError("Invalid worker timings")
    report={k:v for k,v in job.items() if k!="request"}
    report["attempts"]=[dict(x_m=x,passed=passed,pass_count=int(result["pass_count"]),
        elapsed_s=times[0],analysis_s=times[1],scene_s=times[2],early_rejected=False,
        reason=result.get("painting_plan_error") or (None if passed else "Not all original continuous strokes passed full joint preflight"))]
    report["selected_x_m"]=x if passed else None
    if passed and retain_jobs:
        for answer in result["results"]:
            p=np.asarray(answer["product_position_source_units"],float)
            q=np.asarray(answer["product_quaternion_xyzw"],float)
            if p.shape!=(3,) or q.shape!=(4,) or not np.isfinite(p).all() or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1.)>1e-6:
                raise ValueError("Malformed selected worker poses")
        target=base.copy(); target[:3,3]+=axis*(x-current)
        report["validated_job"]=dict(records=group_records(rows,result),plan=result["painting_plan"],
            robot_product_transform=target.tolist(),source_records=copy.deepcopy(rows),
            approved_tilt_deg=float(kwargs.get("fixed_x_max_tilt_deg",10.)))
    return report


def parallel_confirmed_groups(groups,scene,directory,vertices,faces,base,axis,current,
                              product_transform,source_unit,kwargs,retain_jobs,log,stopped,
                              pool_factory=GroupPool,count=None):
    """Return verified reports keyed by original group key, or {} for serial fallback.

    Only exact matched hardware-free scenes are eligible. AT3 is not a caller.
    All primary scene changes are owned/restored by the outer SceneSession.
    """
    from core.confirmed_world_x import confirmed_x
    count=worker_count(len(groups)) if count is None else count
    if count<2 or getattr(scene,"runtime_mode",None)!="hardware_free" or stopped():
        log("[AT2 PARALLEL] Disabled, insufficient CPU/memory headroom, single group, or no dedicated hardware-free runtime; sequential AT2.")
        return {}
    jobs=[]
    keys=[]
    scene.place(base)
    context=scene.parallel_context()
    for key,rows in groups.items():
        x=confirmed_x(rows,current)
        if len(rows)<2: continue
        keys.append(key)
        jobs.append(dict(group_id=key[2],kind=key[0],archive_id=key[1],waypoints=len(rows),
            candidate_count=1,note="Confirmed X only; no alternative search.",
            confirmed_x_m=x,request=dict(records=rows,product_transform=product_transform,
                source_unit=source_unit,axis=axis,current=current,kwargs=kwargs,context=context,job_index=len(jobs))))
    if len(jobs)<2:return {}
    begin=time.perf_counter()
    pool=None
    try:
        pool=pool_factory(directory,vertices,faces,base,context,log,stopped,min(count,len(jobs)))
        if len(pool.workers)<2:
            log("[AT2 PARALLEL] Fewer than two isolated workers available; sequential AT2.")
            return {}
        startup=time.perf_counter()-begin
        log(f"[AT2 PARALLEL] {len(pool.workers)} workers ready in {startup:.3f}s; {len(jobs)} independent groups.")
        outcomes=run_workers(pool.workers,jobs,stopped,log)
        pool.close(); pool=None
        if stopped(): return {}
        # Product is still at the verified base; no two groups ever write the
        # same scene. Discard *all* cloned outcomes if primary context changed.
        if not same_context(scene.parallel_context(),context):
            log("[AT2 PARALLEL] Primary context changed; discarding worker results.")
            return {}
        reports=VerifiedReports(context)
        for i in sorted(outcomes):
            try:
                if not same_context(outcomes[i]["context"],context):
                    raise ValueError("Worker scene/model differs from primary")
                reports[keys[i]]=report_from_outcome(jobs[i],outcomes[i],base,axis,current,kwargs,retain_jobs)
            except (ValueError,TypeError,KeyError,RuntimeError) as exc:
                log(f"[AT2 PARALLEL] Group {jobs[i]['group_id']}: {exc}; serial retry.")
        elapsed=time.perf_counter()-begin
        serial_work=sum(r["attempts"][0]["elapsed_s"] for r in reports.values())
        log(f"[AT2 PARALLEL TIMING] verified={len(reports)}/{len(jobs)}; startup={startup:.3f}s; "
            f"wall={elapsed:.3f}s; summed worker times={serial_work:.3f}s (not a measured sequential run)")
        return reports
    finally:
        if pool is not None:pool.close()
