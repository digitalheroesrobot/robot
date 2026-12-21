"""Optional CUDA planning kernels. Never used for robot execution certification.

The CPU path requires only NumPy. CUDA is lazy, bounded and optional; the same
application configuration is read by the GUI and its ROS analysis subprocess.
"""
import importlib
import json
import os
from pathlib import Path
import threading

import numpy as np

MODES=("auto","cpu","gpu")
CONFIG=Path(__file__).resolve().parents[1]/"openarmx-painting-robot/config/robot_settings.json"
_LOCK=threading.Lock()
_BACKENDS={}


def configured_mode():
    override=os.environ.get("OPENARMX_COMPUTE_BACKEND")
    if override is not None:
        return override.lower() if override.lower() in MODES else "cpu"
    try:
        mode=json.loads(CONFIG.read_text(encoding="utf-8")).get("compute_backend","auto")
        return mode if mode in MODES else "cpu"
    except (OSError,ValueError,TypeError,AttributeError):
        return "auto"


class ComputeBackend:
    def __init__(self, mode="auto", *, log=print, importer=importlib.import_module):
        if mode not in MODES:
            raise ValueError("Unknown compute backend")
        self.requested=mode
        self.log=log
        self.device="CPU"
        self.cp=None
        self.reason="CPU explicitly selected"
        self.gpu_calls=0
        self.cpu_calls=0
        if mode!="cpu":
            try:
                cp=importer("cupy")
                if cp.cuda.runtime.getDeviceCount()<1:
                    raise RuntimeError("No CUDA device")
                with cp.cuda.Device(0):
                    result=cp.asnumpy(cp.asarray([1.,2.],dtype=cp.float64)*2)
                    if not np.array_equal(result,[2.,4.]):
                        raise RuntimeError("CUDA arithmetic self-test failed")
                    props=cp.cuda.runtime.getDeviceProperties(0)
                    name=props.get("name","CUDA device 0")
                    self.device=name.decode(errors="replace") if isinstance(name,bytes) else str(name)
                self.cp=cp
                self.reason="CUDA self-test passed"
            except Exception as exc:
                self.reason=f"{type(exc).__name__}: {exc}"
        self.log(f"[COMPUTE] requested={mode}; active={self.name}; {self.device}; {self.reason}")

    @property
    def name(self):
        return "GPU" if self.cp is not None else "CPU"

    def run(self, name, cpu, gpu, *, size, threshold=4096, check=None):
        """Only optional numerical kernels enter this exception boundary.

        Do not put collision checks, cancellation or execution inside callbacks.
        GPU results are downloaded and checked before returning; any failure
        retries the complete kernel on the unmodified CPU path.
        """
        cp=self.cp
        if cp is not None and size>=threshold:
            try:
                with cp.cuda.Device(0):
                    out=cp.asnumpy(gpu(cp))
                if check is not None and not check(out):
                    raise ValueError("Invalid GPU result")
                self.gpu_calls+=1
                return out
            except Exception as exc:
                self.cp=None
                self.device="CPU"
                self.reason=f"{name}: {type(exc).__name__}: {exc}"
                self.log(f"[COMPUTE] GPU failed; CPU fallback: {self.reason}")
        self.cpu_calls+=1
        return cpu()


def get_backend(mode=None):
    mode=configured_mode() if mode is None else mode
    with _LOCK:
        if mode not in _BACKENDS:
            _BACKENDS[mode]=ComputeBackend(mode)
        return _BACKENDS[mode]


def triangle_points(tri, uv, backend):
    """Equal-area quadrature arithmetic, with unchanged CPU subdivision/weights."""
    tri=np.asarray(tri,dtype=np.float64)
    uv=np.asarray(uv,dtype=np.float64)
    def calc(t,u):
        return (t[:,None,0]+u[None,:,0,None]*(t[:,None,1]-t[:,None,0])
                +u[None,:,1,None]*(t[:,None,2]-t[:,None,0]))
    shape=(len(tri),len(uv),3)
    return backend.run("triangle quadrature",lambda:calc(tri,uv),
        lambda cp:calc(cp.asarray(tri),cp.asarray(uv)),
        size=len(tri)*len(uv),check=lambda x:x.shape==shape and np.isfinite(x).all())


def _batch_fk(xp, chain, q):
    """Batched Rodrigues rotations using the actual loaded seven-joint chain."""
    n=len(q)
    p=xp.zeros((n,3),dtype=q.dtype)
    r=xp.broadcast_to(xp.eye(3,dtype=q.dtype),(n,3,3)).copy()
    origins=xp.zeros((n,q.shape[1],3),dtype=q.dtype)
    axes=xp.zeros_like(origins)
    eye=xp.eye(3,dtype=q.dtype)
    for xyz,rotation,index,axis in chain:
        p=p+(r@xp.asarray(xyz)[None,:,None])[:,:,0]
        r=r@xp.asarray(rotation)
        if index is not None:
            a=xp.asarray(axis)
            origins[:,index]=p
            axes[:,index]=(r@a[:,None])[:,:,0]
            # Rodrigues formula for a fixed local joint axis.
            ax,ay,az=axis
            k=xp.asarray([[0.,-az,ay],[az,0.,-ax],[-ay,ax,0.]])
            angle=q[:,index,None,None]
            r=r@(eye+xp.sin(angle)*k+(1.-xp.cos(angle))*(k@k))
    jp=xp.cross(axes,p[:,None,:]-origins).transpose(0,2,1)
    ja=xp.cross(axes,r[:,None,:,2]).transpose(0,2,1)
    return p,r,jp,ja


def candidate_fk_points(model, points, backend, stop=lambda:None):
    """FK seed matching only, never the authoritative collision/pose validator."""
    points=np.asarray(points,dtype=np.float64)
    result=[]
    # Keep cancellation responsive and bound device memory.
    for begin in range(0,len(points),2048):
        stop()
        q=points[begin:begin+2048]
        def cpu():
            values=[]
            for x in q:
                stop()
                values.append(model.fk(x)[0])
            return np.asarray(values)
        if not hasattr(model,"chain"):
            result.append(cpu())
            continue
        result.append(backend.run("candidate FK",cpu,
            lambda cp:_batch_fk(cp,model.chain,cp.asarray(q))[0],
            size=len(q),threshold=128,
            check=lambda x:x.shape==(len(q),3) and np.isfinite(x).all()))
    return np.concatenate(result) if result else np.empty((0,3))


def axial_gpu_seeds(model, position, orientation, seeds, backend, stop=lambda:None):
    """Parallel damped least-squares proposals; CPU IK must refine/certify each.

    The original CPU search always runs first. This optional recovery pass
    cannot remove any of its candidates or change its validation.
    """
    seeds=np.asarray(seeds,dtype=np.float64)
    if seeds.ndim!=2 or len(seeds)==0:
        return []
    return axial_gpu_seed_batch(model,np.broadcast_to(position,(len(seeds),3)),
        np.broadcast_to(orientation,(len(seeds),3,3)),seeds,backend,stop)


def axial_gpu_seed_batch(model, positions, orientations, seeds, backend, stop=lambda:None):
    """GPU seed proposals for independent targets; CPU validation is mandatory."""
    if backend.cp is None:
        return []
    seeds=np.asarray(seeds,dtype=np.float64)
    positions=np.asarray(positions,dtype=np.float64)
    orientations=np.asarray(orientations,dtype=np.float64)
    if positions.shape!=(len(seeds),3) or orientations.shape!=(len(seeds),3,3):
        raise ValueError("Invalid batched IK target shapes")
    if seeds.ndim!=2 or len(seeds)==0:
        return []
    # Short bounded batches, cancellation between batches.
    out=[]
    for begin in range(0,len(seeds),128):
        stop()
        batch=seeds[begin:begin+128]
        def gpu(cp):
            q=cp.asarray(batch)
            lo=cp.asarray(model.lower); hi=cp.asarray(model.upper)
            goal=cp.asarray(positions[begin:begin+len(batch)]); axis=cp.asarray(orientations[begin:begin+len(batch),:,2])
            damping=1e-4*cp.eye(6,dtype=q.dtype)
            for _ in range(64):
                p,r,jp,ja=_batch_fk(cp,model.chain,q)
                J=cp.concatenate((jp,.25*ja),axis=1)
                error=cp.concatenate((goal-p,.25*(axis-r[:,:,2])),axis=1)
                jt=J.transpose(0,2,1)
                dq=(jt@cp.linalg.solve(J@jt+damping,error[:,:,None]))[:,:,0]
                q=cp.clip(q+cp.clip(dq,-.15,.15),lo,hi)
            return q
        values=backend.run("batched axial IK seeds",lambda:np.empty((0,batch.shape[1])),
                           gpu,size=len(batch),threshold=1,
                           check=lambda x:x.shape==batch.shape and np.isfinite(x).all())
        if len(values)!=len(batch):
            return []
        out.extend(values)
    return out


def cone_proposal_mask(delta, axis, tangent, max_axial, backend):
    """Conservative numerical shortlist; exact cone/facing checks stay on CPU.

    Large independent projection batches can use CUDA. Boundaries are padded
    outwards (double precision); malformed inputs or CUDA failure retain all
    candidates for the unchanged CPU checks.
    """
    delta=np.asarray(delta,dtype=np.float64)
    axis=np.asarray(axis,dtype=np.float64)
    if (backend.cp is None or len(delta)<4096 or not np.isfinite(delta).all()
            or not np.isfinite(axis).all() or not np.isfinite([tangent,max_axial]).all()):
        return np.ones(len(delta),bool)
    def gpu(cp):
        d=cp.asarray(delta); a=cp.asarray(axis)
        axial=cp.sum(d*a,axis=1)
        length2=cp.sum(d*d,axis=1)
        radial2=cp.maximum(0.,length2-axial*axial)
        # Scale the margin with the actual arithmetic magnitudes. It is only
        # for broad-phase selection, never a relaxation of the exact checks.
        guard=1e-9*(1.+cp.sqrt(length2)+abs(max_axial))
        radial_guard=1e-9*(1.+length2+(axial*tangent)**2)
        return ((axial>=-guard)&(axial<=max_axial+guard)
                &(radial2<=(axial*tangent)**2+radial_guard))
    return backend.run("spray cone broadphase",lambda:np.ones(len(delta),bool),gpu,
                       size=len(delta),check=lambda x:x.shape==(len(delta),) and x.dtype==np.bool_)
