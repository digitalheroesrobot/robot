"""Isolated, optional AT3 numerical proposal accelerator. No ROS commands."""
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import uuid

import numpy as np
from scipy.spatial.transform import Rotation


def interpreter(reachability_dir):
    from core.compute_backend import get_backend  # makes shared modules importable
    from Compute_Backend import configured_mode
    if configured_mode()=="cpu" or os.environ.get("OPENARMX_CUROBO","1")=="0":
        return None
    path=Path(os.environ.get("OPENARMX_CUROBO_PYTHON") or
              Path(reachability_dir).parent/".venv-curobo/bin/python").expanduser()
    return path if path.is_file() and os.access(path,os.X_OK) else None


class Session:
    def __init__(self, python, reachability_dir, context, vertices, faces, log, stopped, *, allow_collision=True):
        self.log=log;self.stopped=stopped;self.process=None;self.owner=True
        self.temp=tempfile.TemporaryDirectory(prefix="openarmx-at3-curobo-")
        self.dir=Path(self.temp.name)
        self.output=None
        start=time.perf_counter()
        try:
            config={k:context[k] for k in ("robot_description","joints")}
            config["joints"]=np.asarray(config["joints"],float).tolist()
            self.description=config["robot_description"]
            collision=os.environ.get("OPENARMX_CUROBO_ROBOT_CONFIG")
            if collision and allow_collision:
                mesh=self.dir/"product.obj"
                with mesh.open("w",encoding="ascii") as stream:
                    np.savetxt(stream,np.asarray(vertices,float),fmt="v %.12g %.12g %.12g")
                    np.savetxt(stream,np.asarray(faces,int)+1,fmt="f %d %d %d")
                config.update(collision_config=str(Path(collision).expanduser().resolve()),product_mesh=str(mesh))
            self.write("config.json",config)
            env={**os.environ,"PYTHONNOUSERSITE":"1","PYTHONUTF8":"1"}
            env.pop("PYTHONPATH",None)
            self.output=(self.dir/"worker.log").open("wb")
            self.process=subprocess.Popen([str(python),"-u",str(Path(reachability_dir).resolve()/"AT3_CuRobo.py"),str(self.dir)],
                env=env,stdout=self.output,stderr=subprocess.STDOUT,start_new_session=True)
            self.ready=self.wait("ready.json",180)
            self.write("worker.json",{"pid":self.process.pid})
            self.log(f"[AT3 CUROBO] GPU {self.ready['device']}; v{self.ready['version']}; startup={time.perf_counter()-start:.3f}s")
        except BaseException:
            self.close()
            raise

    def write(self,name,value):
        path=self.dir/name;tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(value,allow_nan=False),encoding="utf-8");tmp.replace(path)

    def wait(self,name,timeout):
        path=self.dir/name;deadline=time.monotonic()+timeout
        while not path.is_file():
            if self.stopped():raise RuntimeError("AT3 cancelled")
            if self.process is not None and self.process.poll() is not None:raise RuntimeError("cuRobo worker exited; inspect installation")
            if self.process is None and hasattr(self,"worker_pid"):
                try:os.kill(self.worker_pid,0)
                except ProcessLookupError as exc:raise RuntimeError("Shared cuRobo worker exited") from exc
            if time.monotonic()>=deadline:raise RuntimeError("cuRobo request timed out")
            time.sleep(.025)
        value=json.loads(path.read_text(encoding="utf-8"));path.unlink()
        if not value.get("ok"):raise RuntimeError(value.get("error","cuRobo request failed"))
        return value

    @classmethod
    def attach(cls,directory,description,log,stopped):
        """Borrow the AT3 parent's idle worker for the synchronous analysis."""
        obj=cls.__new__(cls)
        obj.dir=Path(directory)
        config=json.loads((obj.dir/"config.json").read_text(encoding="utf-8"))
        if config["robot_description"]!=description:
            raise ValueError("Shared GPU worker model differs from live model")
        obj.description=description;obj.log=log;obj.stopped=stopped
        obj.process=None;obj.owner=False
        pid=int(json.loads((obj.dir/"worker.json").read_text(encoding="utf-8"))["pid"])
        if pid<=1:raise ValueError("Invalid shared cuRobo worker identity")
        obj.worker_pid=pid
        os.kill(pid,0)
        return obj

    def request(self,action,**job):
        # Unique response identity prevents a timed-out proposal being consumed
        # by a later stroke or another X candidate.
        token=uuid.uuid4().hex
        self.write("request.json",dict(action=action,token=token,**job))
        return self.wait(token+".result",120)["result"]

    def rank(self,p,r,xs,current,axis,failed):
        from AT3_Ranking import probe_indices
        idx=probe_indices(len(p),failed)
        result=self.request("rank",positions=p[idx].tolist(),orientations=r[idx].tolist(),
            candidates=list(xs),current=current,axis=axis.tolist())
        counts=result["counts"]
        if len(counts)!=len(xs) or any(type(n) is not int or not 0<=n<=len(idx) for n in counts):
            raise ValueError("Invalid cuRobo rank result")
        distances=result.get("distances")
        if distances is None:
            ranked=[xs[i] for i in sorted(range(len(xs)),key=lambda i:-counts[i])]
        else:
            if len(distances)!=len(xs) or not np.isfinite(distances).all():
                raise ValueError("Invalid GPU rank quality")
            ranked=[xs[i] for i in sorted(range(len(xs)),key=lambda i:(-counts[i],distances[i],abs(xs[i]-current),xs[i]))]
        self.log(f"[AT3 CUROBO] ranked {len(xs)} X positions in {result['seconds']:.3f}s; no X discarded")
        return ranked,dict(backend="CUROBO_GPU",ranked=len(xs),probes=len(idx),seconds=result["seconds"])

    def propose(self,rows,p,r,target):
        groups=[]
        previous=None
        for i,row in enumerate(rows):
            group=int(row.get("group_id",int(row.get("stroke_id",0))+1))
            key=(group,int(row.get("stroke_id",group)))
            if key!=previous:groups.append([])
            groups[-1].append(i);previous=key
        pose=np.r_[target[:3,3],Rotation.from_matrix(target[:3,:3]).as_quat()[[3,0,1,2]]].tolist()
        hints={}
        for idx in groups:
            if len(idx)<2:return None
            result=self.request("propose",positions=p[idx].tolist(),orientations=r[idx].tolist(),product_pose=pose)
            self.log(f"[AT3 CUROBO] {result['method']} proposal in {result['seconds']:.3f}s (not validated)")
            if result["joints"] is None:return None
            q=np.asarray(result["joints"],float)
            if q.shape!=(len(idx),7) or not np.isfinite(q).all():raise ValueError("Invalid GPU joint proposal")
            hints.update({str(i+1):j.tolist() for i,j in zip(idx,q)})
        return hints

    def close(self):
        if not self.owner:return
        if self.process is not None and self.process.poll() is None:
            try:
                (self.dir/"shutdown").touch()
                self.process.wait(timeout=2)
            except (OSError,subprocess.TimeoutExpired):
                try:os.killpg(self.process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                self.process.wait()
        if self.output is not None:self.output.close()
        self.temp.cleanup()
