"""Reusable Robot 1 axial-pose inverse workspace index; proposals, never passes.

Forward samples are in the loaded robot base frame. Tool roll is deliberately
free, matching the existing numerical axial IK. The nearest-neighbour metric
is a heuristic only: sparse samples cannot prove unreachability.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import zipfile

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import qmc
from scipy.spatial.transform import Rotation

from Compute_Backend import _batch_fk


def model_key(model, count):
    payload = [2, count, list(model.names), model.lower.tolist(), model.upper.tolist(),
               [[xyz.tolist(), r.tolist(), i, None if a is None else a.tolist()]
                for xyz, r, i, a in model.chain]]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def batch_pose(model, q, backend, cancel):
    """Same chain for CPU/GPU, return TCP and unit spray axis."""
    def run(xp):
        p, r, _, _ = _batch_fk(xp, model.chain, xp.asarray(q))
        return xp.concatenate((p, r[:, :, 2]), axis=1)
    cancel()
    out = backend.run("native inverse workspace FK", lambda: run(np), run, size=len(q),
                      threshold=128, check=lambda a: a.shape==(len(q),6) and np.isfinite(a).all()
                      and np.allclose(np.linalg.norm(a[:,3:],axis=1),1.,atol=1e-6))
    cancel()
    if out.shape!=(len(q),6) or not np.isfinite(out).all():
        raise ValueError("Invalid workspace FK sample")
    return out


class InverseWorkspace:
    def __init__(self, q, pose, span, *, source="built", elapsed=0., gpu_batches=0):
        self.q, self.pose, self.span = q, pose, span
        self.scale = np.array([1.,1.,1.,.20,.20,.20])
        self.tree = cKDTree(pose*self.scale)
        self.info = dict(samples=len(q), source=source, elapsed_s=elapsed, gpu_batches=gpu_batches,
                         kind="SAMPLED_AXIAL_SEED_INDEX_NOT_FEASIBILITY")

    def distances(self, positions, axes):
        features=np.concatenate((positions,axes),axis=-1)*self.scale
        return self.tree.query(features,k=1)[0]

    def seeds(self, positions, axes, *, count=3):
        """Nearest orientation/position matches plus distinct joint branches."""
        features=np.concatenate((positions,axes),axis=-1)*self.scale
        if len(features)==0:
            return []
        _, ix=self.tree.query(features,k=min(32,len(self.q)))
        result=[]
        for row in np.asarray(ix).reshape(len(features),-1):
            choices=[]
            for i in row:
                q=self.q[i]
                if not choices or all(np.linalg.norm((q-prev)/self.span)>.12 for prev in choices):
                    choices.append(q.copy())
                if len(choices)>=count: break
            result.append(np.asarray(choices))
        return result

    def rank_starts(self, local, quat, offsets, starts, product, robot, conveyor):
        """Compare three anchors at each exact proposed moving start."""
        if not len(starts): return [], float("inf")
        ix=np.unique(np.linspace(0,len(local)-1,min(3,len(local)),dtype=int))
        inv=np.linalg.inv(robot)
        xyz=local[ix]@product[:3,:3].T/1000.+product[:3,3]
        xyz=np.broadcast_to(xyz,(len(starts),len(ix),3)).copy()
        xyz[:,:,0]+=conveyor/1000.*(np.asarray(starts)[:,None]+offsets[ix])
        xyz=xyz@inv[:3,:3].T+inv[:3,3]
        axis=Rotation.from_quat(quat[ix]).apply([0.,0.,1.])@product[:3,:3].T@inv[:3,:3].T
        errors=self.distances(xyz,np.broadcast_to(axis,xyz.shape))
        # Penalize a bad anchor even if the remaining poses are near samples.
        score=errors.max(axis=1)+.5*errors.mean(axis=1)
        order=np.argsort(score,kind="stable")
        return [float(starts[i]) for i in order],float(score[order[0]])


def load_or_build(model, backend, cancel, progress, *, count=131072, cache_dir=None):
    """Deterministic low-discrepancy joint sampling; cache keyed by actual chain."""
    if not 1024<=count<=2_000_000:
        raise ValueError("Native map sample count must be 1024–2000000")
    key=model_key(model,count)
    start=time.monotonic()
    directory=Path(cache_dir) if cache_dir is not None else Path(
        os.environ.get("XDG_CACHE_HOME",str(Path.home()/".cache")))/"openarmx"/"native_workspace"
    path=directory/(key+".npz")
    cancel()
    try:
        with np.load(path,allow_pickle=False) as data:
            q,pose=data["q"],data["pose"]
        if (q.shape!=(count,len(model.lower)) or pose.shape!=(count,6) or
            not np.isfinite(q).all() or not np.isfinite(pose).all() or
            np.any(q<model.lower) or np.any(q>model.upper) or
            not np.allclose(np.linalg.norm(pose[:,3:],axis=1),1.,atol=1e-6)):
            raise ValueError("Stale or malformed workspace map")
        # Check deterministic samples against independent reference FK. Even a
        # wrong cache can only affect priority, never pass a validation.
        for i in np.linspace(0,count-1,12,dtype=int):
            cancel()
            p,r,*_=model.fk(q[i])
            if not np.allclose(pose[i],np.r_[p,r[:,2]],atol=1e-8):
                raise ValueError("Workspace FK cache mismatch")
        result=InverseWorkspace(q,pose,model.span,source="cache",elapsed=time.monotonic()-start)
        progress(f"[NATIVE V4 MAP] loaded {count:,} Robot 1 axial samples from cache")
        return result
    except (OSError,ValueError,KeyError,EOFError,zipfile.BadZipFile):
        pass
    # Sobol power-of-two prefix ensures deterministic coverage in joint space.
    sampler=qmc.Sobol(d=len(model.lower),scramble=True,seed=19)
    q=model.lower+sampler.random_base2(int(np.ceil(np.log2(count))))[:count]*model.span
    pose=np.empty((count,6)); gpu_before=backend.gpu_calls
    for i in range(0,count,8192):
        cancel()
        pose[i:i+8192]=batch_pose(model,q[i:i+8192],backend,cancel)
        if i==0 or i+8192>=count:
            progress(f"[NATIVE V4 MAP] FK {min(i+8192,count):,}/{count:,} samples; {backend.name}")
    cancel()
    try:
        directory.mkdir(parents=True,exist_ok=True)
        fd,tmp=tempfile.mkstemp(prefix=".workspace-",suffix=".npz",dir=directory)
        try:
            with os.fdopen(fd,"wb") as stream: np.savez_compressed(stream,q=q,pose=pose)
            os.replace(tmp,path)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
    except OSError as exc:
        progress(f"[NATIVE V4 MAP] cache unavailable: {exc}")
    result=InverseWorkspace(q,pose,model.span,elapsed=time.monotonic()-start,
                            gpu_batches=backend.gpu_calls-gpu_before)
    progress(f"[NATIVE V4 MAP] built {count:,} samples in {result.info['elapsed_s']:.2f}s; "
             f"GPU batches={result.info['gpu_batches']}; seeds only")
    return result
