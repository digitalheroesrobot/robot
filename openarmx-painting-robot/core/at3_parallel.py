"""Independent, disposable Linux planning workers for AT3 (never execution).

Candidate failures count only after a matching scene/model has been verified.
Successful proposals are always revalidated on the original AT3 runtime.
"""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid

import numpy as np


def json_value(value):
    if isinstance(value,np.ndarray): return value.tolist()
    if isinstance(value,np.generic): return value.item()
    raise TypeError(f"Unsupported AT3 worker value: {type(value).__name__}")


def atomic_json(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,default=json_value,allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def same_context(actual,expected):
    """Only allow matching hardware-free runtime, complete background and model."""
    try:
        a=np.asarray(actual["joints"],float); b=np.asarray(expected["joints"],float)
        return (actual["mode"]==expected["mode"]=="hardware_free"
                and isinstance(actual["model_sha256"],str) and len(actual["model_sha256"])==64
                and all(c in "0123456789abcdef" for c in actual["model_sha256"])
                and isinstance(actual["background"],dict) and bool(actual["background"])
                and actual["model_sha256"]==expected["model_sha256"]
                and actual["background"]==expected["background"]
                and a.shape==b.shape==(7,) and np.isfinite(a).all() and np.isfinite(b).all()
                and np.allclose(a,b,atol=1e-6,rtol=0))
    except (KeyError,TypeError,ValueError):
        return False


def worker_count():
    cpu=len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else (os.cpu_count() or 1)
    try: requested=int(os.environ.get("OPENARMX_AT3_WORKERS","2"))
    except ValueError: requested=2
    return max(0,min(4,requested,cpu//2))


def isolated_command(script, directory):
    # Network namespace: no robot/PLC/LAN access. Mount + IPC namespaces and
    # private /dev/shm: no shared-memory DDS traffic. PID namespace: killing
    # its init tears down even child processes that start their own sessions.
    setup=('set -eu; mount --make-rprivate /; '
           'mount -t tmpfs -o mode=1777,size=256m tmpfs /dev/shm; '
           'ip link set lo up; exec "$@"')
    return ["unshare","--user","--map-root-user","--mount","--net","--ipc","--pid",
            "--fork","--kill-child=SIGKILL","--mount-proc","bash","-c",setup,
            "at3-isolated",sys.executable,"-u",str(script),str(directory)]


def isolated_env(directory,number):
    env=os.environ.copy()
    for key in ("ROS_DISCOVERY_SERVER","ROS_STATIC_PEERS","ROS_AUTOMATIC_DISCOVERY_RANGE",
                "FASTDDS_DEFAULT_PROFILES_FILE","FASTRTPS_DEFAULT_PROFILES_FILE","CYCLONEDDS_URI"):
        env.pop(key,None)
    # Unique local domains are additional defense; namespace isolation is
    # mandatory even if the chosen domain already exists on the host.
    env.update(ROS_DOMAIN_ID=str(70+number),ROS_LOCALHOST_ONLY="1",
               ROS_LOG_DIR=str(directory/"ros_logs"),PYTHONUNBUFFERED="1",
               PYTHONUTF8="1",PYTHONIOENCODING="utf-8",
               OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENARMX_CUROBO="0",
               OPENARMX_CUROBO_PRIMARY="0",OPENARMX_CUROBO_SESSION_DIR="")
    return env


class Worker:
    def __init__(self,root,number,config,log):
        self.number=number;self.log=log;self.process=None
        self.directory=root/f"worker_{number}";self.directory.mkdir()
        config=dict(config,host_namespaces={name:os.readlink(f"/proc/self/ns/{name}")
                                           for name in ("net","ipc","mnt","pid")},
                    host_shm_device=os.stat("/dev/shm").st_dev,domain_id=str(70+number))
        atomic_json(self.directory/"config.json",config)
        self.log_path=self.directory/"worker.log"
        self.cancel_file=None

    def start(self,stopped):
        with self.log_path.open("w",encoding="utf-8") as output:
            self.process=subprocess.Popen(isolated_command(Path(__file__).with_name("at3_worker.py"),self.directory),
                env=isolated_env(self.directory,self.number),stdout=output,stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,start_new_session=True,close_fds=True)
        try:
            data=self.response(self.directory/"ready.json",stopped,90.)
            if not data.get("ok"): raise RuntimeError(data.get("error","Worker startup rejected"))
            self.log(f"[AT3 WORKER {self.number}] Isolated MoveIt runtime and matching scene verified.")
            return True
        except Exception as exc:
            self.log(f"[AT3 WORKER {self.number}] Startup unavailable: {exc}; serial fallback.")
            self.close(force=True)
            return False

    def response(self,path,stopped,timeout):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            if path.is_file():
                data=json.loads(path.read_text(encoding="utf-8"))
                path.unlink()
                return data
            if self.process.poll() is not None:
                tail=self.log_path.read_text(encoding="utf-8",errors="replace")[-1200:]
                raise RuntimeError("Isolated planner exited: "+tail.strip())
            if stopped(): raise RuntimeError("AT3 worker cancelled")
            time.sleep(.05)
        raise RuntimeError("Isolated planner timed out")

    def analyse(self,x,request):
        token=uuid.uuid4().hex
        self.cancel_file=self.directory/(token+".stop")
        response=self.directory/(token+".result")
        try:
            atomic_json(self.directory/"request.json",dict(request,x=float(x),token=token))
            data=self.response(response,lambda:False,1800.)
            if not data.get("ok"): raise RuntimeError(data.get("error","Worker analysis failed"))
            if data.get("x")!=x or data.get("token")!=token:
                raise RuntimeError("Invalid worker response identity")
            return data
        finally:
            if self.cancel_file is not None:self.cancel_file.unlink(missing_ok=True)
            self.cancel_file=None

    def cancel(self):
        # The request might not have reached the worker yet. The per-request
        # stop marker is checked before and throughout its AT2 subprocess.
        if self.cancel_file is not None:self.cancel_file.touch()

    def close(self,force=False):
        if self.process is None:return
        if self.process.poll() is None and not force:
            (self.directory/"shutdown").touch()
            try:self.process.wait(timeout=8.)
            except subprocess.TimeoutExpired:pass
        if self.process.poll() is None:
            # The unshare wrapper has --kill-child, and its child is PID 1
            # of the private namespace; no unrelated host process is killed.
            try:os.killpg(self.process.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            self.process.wait(timeout=5.)


class Pool:
    def __init__(self,directory,vertices,faces,base,context,log,stopped,count=None):
        self.log=log;self.stopped=stopped;self.workers=[]
        self.count=worker_count() if count is None else count
        self.temp=None
        if self.count<2 or sys.platform!="linux" or any(not shutil.which(x) for x in ("unshare","ip","mount")):
            log("[AT3 PARALLEL] Isolated workers unavailable or disabled; using original sequential AT2.")
            return
        self.temp=tempfile.TemporaryDirectory(prefix="openarmx_at3_workers_")
        try:
            root=Path(self.temp.name); mesh=root/"mesh.npz"
            np.savez(mesh,vertices=vertices,faces=faces,base=base)
            config=dict(reachability_dir=str(Path(directory).resolve()),mesh=str(mesh),context=context)
            all_workers=[Worker(root,n+1,config,log) for n in range(self.count)]
            self.workers=all_workers
            with ThreadPoolExecutor(max_workers=self.count) as executor:
                futures=[executor.submit(w.start,stopped) for w in all_workers]
                ready=[w for w,f in zip(all_workers,futures) if f.result()]
            self.workers=ready
            if len(ready)<2:
                self.close()
            else:
                log(f"[AT3 PARALLEL] {len(ready)} independent MoveIt workers ready.")
        except BaseException:
            self.close()
            raise

    def scan(self,candidates,request):
        """Dynamic per-group work queue. Never accept a worker-only PASS."""
        self.workers=[w for w in self.workers if w.process is not None and w.process.poll() is None]
        return scan_workers(self.workers,candidates,request,self.stopped,self.log)

    def close(self):
        for w in self.workers:w.close()
        self.workers=[]
        if self.temp is not None:
            self.temp.cleanup();self.temp=None


def scan_workers(workers,candidates,request,stopped,log):
    """Only verified complete worker outcomes remove negative X candidates.

    Errors, cancelled tasks and unstarted work remain eligible for serial AT2.
    """
    pending=list(candidates);active={};rejected=set();attempts=[];winner=None
    if len(workers)<2:return winner,list(candidates),attempts
    executor=ThreadPoolExecutor(max_workers=len(workers))
    start=time.perf_counter()
    last_update=start
    def launch(worker):
        if pending and not stopped():
            x=pending.pop(0)
            log(f"[AT3 WORKER {worker.number}] Full AT2 at X={x:.6f} m")
            active[executor.submit(worker.analyse,x,request)]=(worker,x)
    try:
        for worker in workers:launch(worker)
        while active and not stopped() and winner is None:
            done,_=wait(active,timeout=.1,return_when=FIRST_COMPLETED)
            if time.perf_counter()-last_update>=15.:
                log(f"[AT3 PARALLEL] {len(active)} workers planning; {len(pending)} queued; "
                    f"{len(attempts)} completed; elapsed {time.perf_counter()-start:.1f}s")
                last_update=time.perf_counter()
            # Stable priority within the same completion batch.
            for future in sorted(done,key=lambda f:candidates.index(active[f][1])):
                worker,x=active.pop(future)
                try:
                    result=future.result()
                    if result.get("stopped"):continue
                    if type(result.get("passed")) is not bool:raise RuntimeError("Incomplete worker result")
                    attempts.append(dict(x_m=x,worker=worker.number,passed=result["passed"],
                        pass_count=result["pass_count"],reason=result.get("reason"),
                        elapsed_s=result["elapsed_s"],analysis_s=result["analysis_s"],
                        scene_s=result["scene_s"],early_rejected=result.get("early_rejected",False)))
                    log(f"[AT3 WORKER {worker.number}] X={x:.6f}: "
                        +("provisional PASS" if result["passed"] else "rejected"))
                    if result["passed"]:
                        winner=x
                        break
                    rejected.add(x)
                except Exception as exc:
                    log(f"[AT3 WORKER {worker.number}] {exc}; candidate retained for serial AT2.")
                    worker.close(force=True)
                    continue
                launch(worker)
    finally:
        # Cancel all in-flight proposals before returning to primary scene.
        for worker,_ in active.values():worker.cancel()
        _,unfinished=wait(active,timeout=8.)
        for future in unfinished:
            worker,_=active[future];worker.close(force=True)
        executor.shutdown(wait=True)
    remaining=[x for x in candidates if x not in rejected and x!=winner]
    log(f"[AT3 PARALLEL] {len(attempts)} completed; wall time {time.perf_counter()-start:.3f}s")
    return winner,remaining,attempts
