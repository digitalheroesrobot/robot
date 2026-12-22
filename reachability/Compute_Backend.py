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


def _prepare_batch_chain(xp, chain):
    """Convert immutable FK constants once per numerical proposal batch."""
    prepared = []
    for xyz, rotation, index, axis in chain:
        if index is None:
            prepared.append((xp.asarray(xyz), xp.asarray(rotation), index, None, None, None))
            continue
        ax, ay, az = axis
        skew = xp.asarray([[0., -az, ay], [az, 0., -ax], [-ay, ax, 0.]])
        prepared.append((xp.asarray(xyz), xp.asarray(rotation), index,
                         xp.asarray(axis), skew, skew @ skew))
    return prepared


def _batch_fk_prepared(xp, chain, q, *, full_orientation=False):
    """Batched Rodrigues FK/Jacobians for a prepared numerical chain."""
    n = len(q)
    p = xp.zeros((n, 3), dtype=q.dtype)
    r = xp.broadcast_to(xp.eye(3, dtype=q.dtype), (n, 3, 3)).copy()
    origins = xp.zeros((n, q.shape[1], 3), dtype=q.dtype)
    axes = xp.zeros_like(origins)
    eye = xp.eye(3, dtype=q.dtype)
    for xyz, rotation, index, axis, skew, skew_squared in chain:
        p = p + (r @ xyz[None, :, None])[:, :, 0]
        r = r @ rotation
        if index is not None:
            origins[:, index] = p
            axes[:, index] = (r @ axis[:, None])[:, :, 0]
            angle = q[:, index, None, None]
            r = r @ (eye + xp.sin(angle)*skew + (1.-xp.cos(angle))*skew_squared)
    jp = xp.cross(axes, p[:, None, :] - origins).transpose(0, 2, 1)
    if full_orientation:
        # Angular derivative of each rotation-matrix column about the
        # spatial joint axis. Flatten in row-major matrix order (9 x 7).
        ja=xp.cross(axes[:,:,None,:],r.transpose(0,2,1)[:,None,:,:]).transpose(0,3,2,1).reshape(n,9,7)
    else:
        ja = xp.cross(axes, r[:, None, :, 2]).transpose(0, 2, 1)
    return p, r, jp, ja


def _batch_fk(xp, chain, q, *, full_orientation=False):
    """Batched FK using the actual loaded seven-joint chain."""
    return _batch_fk_prepared(xp, _prepare_batch_chain(xp, chain), q, full_orientation=full_orientation)


def damped_axial_proposals(xp, model, seeds, goals, directions, *,
                          iterations, clip_initial):
    """Shared numerical IK proposal kernel; not a feasibility validator.

    Ranking uses 24 iterations with clipped seeds; axial recovery uses 64
    without initial clipping. Keep both existing algorithms' parameters.
    All arrays and fixed chain transforms are prepared only for this batch,
    never cached across robot descriptions or validation calls.
    """
    lo = xp.asarray(model.lower)
    hi = xp.asarray(model.upper)
    q = xp.asarray(seeds)
    if clip_initial:
        q = xp.clip(q, lo, hi)
    goal = xp.asarray(goals)
    direction = xp.asarray(directions)
    chain = _prepare_batch_chain(xp, model.chain)
    damping = 1e-4 * xp.eye(6, dtype=q.dtype)
    for _ in range(iterations):
        p, r, jp, ja = _batch_fk_prepared(xp, chain, q)
        jac = xp.concatenate((jp, .25*ja), axis=1)
        error = xp.concatenate((goal-p, .25*(direction-r[:, :, 2])), axis=1)
        jt = jac.transpose(0, 2, 1)
        dq = (jt @ xp.linalg.solve(jac @ jt+damping, error[:, :, None]))[:, :, 0]
        q = xp.clip(q + xp.clip(dq, -.15, .15), lo, hi)
    return q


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
            return damped_axial_proposals(
                cp, model, batch, positions[begin:begin+len(batch)],
                orientations[begin:begin+len(batch), :, 2],
                iterations=64, clip_initial=False)
        values=backend.run("batched axial IK seeds",lambda:np.empty((0,batch.shape[1])),
                           gpu,size=len(batch),threshold=1,
                           check=lambda x:x.shape==batch.shape and np.isfinite(x).all())
        if len(values)!=len(batch):
            return []
        out.extend(values)
    return out


def _cone_metrics(xp, delta, normals, axis, tangent):
    # Keep the original FP64 expressions; no approximate ray or mesh test.
    axial=xp.einsum("ij,j->i",delta,axis)
    length=xp.linalg.norm(delta,axis=1)
    radial2=xp.maximum(0.,length**2-axial**2)
    facing=xp.einsum("ij,ij->i",normals,-delta)-.02*length
    return axial,radial2-(axial*tangent)**2,facing,length


def cone_mask(delta, normals, axis, tangent, max_axial, backend):
    """Cone/facing broad phase only. Near-boundary decisions use original CPU math."""
    delta=np.asarray(delta,dtype=np.float64)
    normals=np.asarray(normals,dtype=np.float64)
    axis=np.asarray(axis,dtype=np.float64)
    def cpu(d=delta,n=normals):
        axial=np.einsum("ij,j->i",d,axis)
        length=np.linalg.norm(d,axis=1)
        radial2=np.maximum(0.,length**2-axial**2)
        facing=np.einsum("ij,ij->i",n,-d)>.02*length
        return (axial>0)&(axial<=max_axial)&(radial2<=(axial*tangent)**2)&facing
    def gpu(cp):
        a,r,f,length=_cone_metrics(cp,cp.asarray(delta),cp.asarray(normals),cp.asarray(axis),tangent)
        passed=(a>0)&(a<=max_axial)&(r<=0)&(f>0)
        # FP64 roundoff near any of the four original decision boundaries
        # falls back to CPU. Non-finite intermediate values also fall back.
        linear_tol=1e-10*cp.maximum(1.,length)
        squared_tol=1e-10*cp.maximum(1.,length**2)
        near=(cp.abs(a)<=linear_tol)|(cp.abs(a-max_axial)<=linear_tol)|(
            cp.abs(r)<=squared_tol)|(cp.abs(f)<=linear_tol)|(
            ~cp.isfinite(a)|~cp.isfinite(r)|~cp.isfinite(f)|~cp.isfinite(length))
        return cp.where(near,2,passed).astype(cp.uint8)
    result=backend.run("spray cone broad phase",cpu,gpu,size=len(delta),threshold=16384,
        check=lambda x:x.shape==(len(delta),) and x.dtype==np.uint8 and np.isin(x,[0,1,2]).all())
    near=result==2
    if near.any():
        result[near]=cpu(delta[near],normals[near])
    return result.astype(bool)


class CoverageUnion:
    """Bounded GPU sparse footprint unions; CPU weights and ranking stay exact.

    Binary unit/sample associations are counted with FP64 (integer counts are
    exact within the existing 30-million-association budget). Never move CAD
    visibility or collision queries into this kernel.
    """
    def __init__(self,matrix,backend):
        self.matrix=matrix
        self.backend=backend
        self.device_matrix=None

    def covered(self,active):
        active=np.asarray(active,dtype=bool)
        rows,units=active.shape
        samples=self.matrix.shape[1]
        if units!=self.matrix.shape[0]:
            raise ValueError("Invalid coverage union shape")
        def cpu():
            out=np.zeros((rows,samples),bool)
            for i,row in enumerate(active):
                if row.any():
                    out[i,self.matrix[row].indices]=True
            return out
        def gpu(cp):
            if self.device_matrix is None:
                sparse=importlib.import_module("cupyx.scipy.sparse")
                self.device_matrix=sparse.csr_matrix(
                    (cp.ones(self.matrix.nnz,dtype=cp.float64),
                     cp.asarray(self.matrix.indices),cp.asarray(self.matrix.indptr)),
                    shape=self.matrix.shape).T.tocsr()
            counts=self.device_matrix @ cp.asarray(active.T,dtype=cp.float64)
            # Check counts before the boolean conversion; invalid outputs
            # fail closed to the original CPU sparse union.
            valid=cp.isfinite(counts)&(counts>=0)&(counts<=units)&(counts==cp.floor(counts))
            return cp.where(valid,counts>0,2).T.astype(cp.uint8)
        result=self.backend.run("World X sparse coverage union",cpu,gpu,
            size=self.matrix.nnz*rows if rows>=4 else 0,threshold=2_000_000,
            check=lambda x:x.shape==(rows,samples) and x.dtype==np.uint8 and np.isin(x,[0,1]).all())
        if self.backend.cp is None:
            self.device_matrix=None
        return result.astype(bool,copy=False)


def optimizer_fk_batch(model, points, backend, stop=lambda:None, *, full_orientation=False):
    """Full FK/Jacobians for numerical proposals, never final certification.

    For the actual URDF AxialIK model, use the same Rodrigues chain in NumPy
    or CUDA batches. Custom models retain their exact scalar implementation.
    All final FK, geometry, limits and collision validators remain scalar/live.
    """
    from Axial_IK import AxialIK
    q=np.asarray(points,dtype=np.float64)
    if q.ndim!=2 or q.shape[1]!=7:
        raise ValueError("Invalid optimizer joint batch")
    # Do not bypass custom or overridden FK implementations.
    supported=(type(model) is AxialIK and getattr(model.fk,"__func__",None) is AxialIK.fk
               and hasattr(model,"chain"))
    rows_orientation=9 if full_orientation else 3
    columns=33+rows_orientation*7
    out=[]
    for start in range(0,len(q),512):
        stop()
        batch=q[start:start+512]
        def pack(xp,values):
            p,r,jp,ja=_batch_fk(xp,model.chain,values,full_orientation=full_orientation)
            return xp.concatenate((p,r.reshape(-1,9),jp.reshape(-1,21),ja.reshape(-1,rows_orientation*7)),axis=1)
        def scalar():
            rows=[]
            for joints in batch:
                stop()
                p,r,jp,ja=model.fk(joints)
                if full_orientation:
                    # Custom models keep their own FK, including test models.
                    eps=1e-6
                    ja=np.column_stack([(model.fk(joints+eps*d)[1]-r).ravel()/eps for d in np.eye(7)])
                rows.append(np.r_[p,r.ravel(),jp.ravel(),ja.ravel()])
            return np.asarray(rows)
        if not supported or (len(batch)<16 and not full_orientation):
            values=scalar()
        else:
            def cpu():
                result=pack(np,batch)
                # Preserve the original solver's scalar behavior on invalid
                # intermediate arithmetic; never hide a failed evaluation.
                return result if np.isfinite(result).all() else scalar()
            values=backend.run("optimizer FK/Jacobians",cpu,lambda cp:pack(cp,cp.asarray(batch)),
                size=len(batch),threshold=256,
                check=lambda a:a.shape==(len(batch),columns) and np.isfinite(a).all())
        out.append(values)
    data=np.concatenate(out,axis=0) if out else np.empty((0,columns))
    return data[:,:3],data[:,3:12].reshape(-1,3,3),data[:,12:33].reshape(-1,3,7),data[:,33:].reshape(-1,rows_orientation,7)
