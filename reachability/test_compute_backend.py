"""Offline simulation of CUDA dispatch and existing CPU numerical contracts."""
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from Compute_Backend import (ComputeBackend, candidate_fk_points, triangle_points,
                             axial_gpu_seeds, _batch_fk, configured_mode, cone_mask, CoverageUnion, optimizer_fk_batch,
                             damped_axial_proposals)
from benchmark_compute_backend import fixture

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"openarmx-painting-robot"))
from core.fast_paint_coverage import _triangle_samples


class Device:
    def __init__(self,index): pass
    def __enter__(self): return self
    def __exit__(self,*args): pass


class EmulatedCuPy:
    """NumPy-backed device interface, NOT real GPU or performance evidence."""
    cuda=SimpleNamespace(Device=Device,runtime=SimpleNamespace(
        getDeviceCount=lambda:1,getDeviceProperties=lambda _:{"name":b"emulated"}))
    asnumpy=staticmethod(np.asarray)
    def __getattr__(self,name): return getattr(np,name)


def backend():
    return ComputeBackend("auto",importer=lambda _:EmulatedCuPy(),log=lambda _:None)


class BackendTests(unittest.TestCase):
    def test_cpu_only_never_imports_cuda(self):
        def fail(_): self.fail("CPU must not import CUDA")
        self.assertEqual(ComputeBackend("cpu",importer=fail,log=lambda _:None).name,"CPU")

    def test_missing_gpu(self):
        def fail(_): raise ImportError("No CuPy")
        for mode in ("auto","gpu"):
            self.assertEqual(ComputeBackend(mode,importer=fail,log=lambda _:None).name,"CPU")

    def test_no_cuda_device(self):
        cp=EmulatedCuPy()
        cp.cuda=SimpleNamespace(runtime=SimpleNamespace(getDeviceCount=lambda:0))
        b=ComputeBackend("auto",importer=lambda _:cp,log=lambda _:None)
        self.assertEqual(b.name,"CPU")

    def test_gpu_error_and_invalid_output_fallback(self):
        for gpu in (lambda _: (_ for _ in ()).throw(MemoryError("OOM")),lambda _:np.array([np.nan])):
            b=backend()
            result=b.run("test",lambda:np.array([42.]),gpu,size=4096,check=lambda x:np.isfinite(x).all())
            np.testing.assert_array_equal(result,[42.])
            self.assertEqual(b.name,"CPU")

    def test_small_batch_cpu(self):
        b=backend()
        result=b.run("test",lambda:10,lambda _:self.fail("small batch launched GPU"),size=2)
        self.assertEqual(result,10)
        self.assertEqual(b.gpu_calls,0)

    def test_sampling_parity(self):
        _,rng=fixture()
        tri=rng.random((600,3,3))*30
        faces=np.arange(tri.size//3).reshape(-1,3)
        args=(tri.reshape(-1,3),faces,np.ones(len(faces),bool),1.,threading.Event(),2_000_000)
        b=backend()
        cpu=_triangle_samples(*args,backend=ComputeBackend("cpu",log=lambda _:None))
        gpu=_triangle_samples(*args,backend=b)
        self.assertGreater(b.gpu_calls,0)
        for a,c in zip(cpu,gpu): np.testing.assert_allclose(a,c,rtol=0,atol=1e-12)

    def test_cone_predicate_boundary_parity_and_cpu_fallback(self):
        _,rng=fixture()
        delta=rng.uniform(-100.,100.,(20000,3))
        delta[:6]=[[0,0,0],[0,0,100],[50,0,100],[50+1e-12,0,100],
                   [0,0,100+1e-12],[0,0,1e-12]]
        normals=np.broadcast_to([0.,0.,-1.],delta.shape)
        axis=np.array([0.,0.,1.])
        cpu=ComputeBackend("cpu",log=lambda _:None)
        gpu=backend()
        expected=cone_mask(delta,normals,axis,.5,100.,cpu)
        actual=cone_mask(delta,normals,axis,.5,100.,gpu)
        np.testing.assert_array_equal(actual,expected)
        self.assertEqual(gpu.gpu_calls,1)
        gpu=backend()
        with patch("Compute_Backend._cone_metrics",side_effect=RuntimeError("CUDA error")):
            np.testing.assert_array_equal(cone_mask(delta,normals,axis,.5,100.,gpu),expected)
        self.assertEqual(gpu.name,"CPU")

    def test_cone_visibility_still_called_on_original_cpu_candidates(self):
        from core.fast_paint_coverage import cone_hit_indices
        from scipy.spatial import cKDTree
        _,rng=fixture()
        points=rng.uniform([-10.,-10.,30.],[10.,10.,60.],(20000,3))
        ids=np.zeros(len(points),int)
        normals=np.array([[0.,0.,-1.]])
        seen=[]
        class Surface:
            def visible(self,p,targets):
                seen.extend(targets.copy())
                return targets[:,0]>0
        args=(np.zeros(3),np.array([0.,0.,1.]),points,ids,normals,cKDTree(points),
              np.zeros(len(points),bool),.5,100.,120.,Surface(),lambda:None)
        cpu=cone_hit_indices(*args,backend=ComputeBackend("cpu",log=lambda _:None))
        before=np.array(seen)
        seen.clear()
        gpu=backend()
        actual=cone_hit_indices(*args,backend=gpu)
        self.assertEqual(gpu.gpu_calls,1)
        np.testing.assert_array_equal(actual,cpu)
        np.testing.assert_array_equal(seen,before)

    def test_sparse_coverage_union_exact_parity_and_fallback(self):
        from scipy import sparse
        _,rng=fixture()
        matrix=sparse.random(256,4096,density=.35,random_state=42,format="csr")
        matrix.data[:]=1
        active=rng.random((12,256))>.85
        active[0]=False
        active[1]=True
        cpu=CoverageUnion(matrix,ComputeBackend("cpu",log=lambda _:None))
        expected=cpu.covered(active)
        gpu=backend()
        union=CoverageUnion(matrix,gpu)
        with patch("Compute_Backend.importlib.import_module",return_value=sparse):
            result=union.covered(active)
            np.testing.assert_array_equal(result,expected)
            np.testing.assert_array_equal(union.covered(active[::-1]),expected[::-1])
        self.assertEqual(gpu.gpu_calls,2)
        self.assertTrue(expected[1].all())
        self.assertFalse(expected[0].any())
        gpu=backend()
        with patch("Compute_Backend.importlib.import_module",side_effect=ImportError("cuSPARSE missing")):
            np.testing.assert_array_equal(CoverageUnion(matrix,gpu).covered(active),expected)
        self.assertEqual(gpu.name,"CPU")

    def test_fk_and_jacobian_parity(self):
        model,rng=fixture()
        q=rng.uniform(model.lower,model.upper,(512,7))
        b=backend()
        result=candidate_fk_points(model,q,b)
        self.assertGreater(b.gpu_calls,0)
        full=_batch_fk(np,model.chain,q)
        for i,x in enumerate(q):
            exact=model.fk(x)
            np.testing.assert_allclose(result[i],exact[0],rtol=0,atol=1e-12)
            for v,e in zip(full,exact): np.testing.assert_allclose(v[i],e,rtol=0,atol=1e-12)

    def test_optimizer_full_fk_cpu_gpu_and_failure_parity(self):
        model,rng=fixture()
        q=rng.uniform(model.lower,model.upper,(777,7))
        expected=tuple(np.asarray(x) for x in zip(*(model.fk(z) for z in q)))
        gpu=backend()
        for b in (ComputeBackend("cpu",log=lambda _:None),gpu):
            actual=optimizer_fk_batch(model,q,b)
            for a,e in zip(actual,expected):
                np.testing.assert_allclose(a,e,atol=1e-12,rtol=0)
        self.assertEqual(gpu.gpu_calls,2)
        gpu=backend()
        original=_batch_fk
        with patch("Compute_Backend._batch_fk",side_effect=lambda xp,*args,**kwargs:
                original(xp,*args,**kwargs) if xp is np else (_ for _ in ()).throw(RuntimeError("CUDA failure"))):
            actual=optimizer_fk_batch(model,q,gpu)
        self.assertEqual(gpu.name,"CPU")
        for a,e in zip(actual,expected):
            np.testing.assert_allclose(a,e,atol=1e-12,rtol=0)

    def test_optimizer_fk_does_not_bypass_custom_fk_or_cancel(self):
        model,rng=fixture()
        q=rng.uniform(model.lower,model.upper,(512,7))
        gpu=backend()
        with patch.object(model,"fk",wraps=model.fk) as fk:
            optimizer_fk_batch(model,q,gpu)
            self.assertEqual(fk.call_count,len(q))
        self.assertEqual(gpu.gpu_calls,0)
        def stop(): raise InterruptedError("cancel")
        with self.assertRaises(InterruptedError):
            optimizer_fk_batch(model,q,gpu,stop)

    def test_source_matching_parity(self):
        from Fixed_X_Dynamics import source_seeds
        model,_=fixture()
        samples=np.linspace(np.zeros(7),np.array([.3,-.2,.15,.1,-.1,.2,.1]),512)
        pose=[]
        for q in samples[::32]:
            p,r,_,_=model.fk(q)
            pose.append([*p,*Rotation.from_matrix(r).as_quat()])
        p,r,_,_=model.fk(samples[-1])
        pose.append([*p,*Rotation.from_matrix(r).as_quat()])
        cpu=ComputeBackend("cpu",log=lambda _:None)
        gpu=backend()
        with patch("Compute_Backend.get_backend",return_value=cpu):
            expected=source_seeds(model,samples,pose)
        with patch("Compute_Backend.get_backend",return_value=gpu):
            actual=source_seeds(model,samples,pose)
        self.assertGreater(gpu.gpu_calls,0)
        np.testing.assert_array_equal(actual,expected)

    def test_cancel_not_swallowed(self):
        b=backend()
        model,rng=fixture()
        def stop(): raise InterruptedError("cancel")
        with self.assertRaises(InterruptedError):
            candidate_fk_points(model,rng.uniform(-2,2,(512,7)),b,stop)
        self.assertEqual(b.name,"GPU")

    def test_shared_axial_kernel_matches_original_iteration_rules(self):
        model, rng = fixture()
        targets = rng.uniform(-.5, .5, (16, 7))
        p, r, _, _ = _batch_fk(np, model.chain, targets)
        seeds = targets + .15
        seeds[0, 0] = model.upper[0] + .2
        direction = r[:, :, 2]

        for iterations, clip_initial in ((24, True), (64, False)):
            with self.subTest(iterations=iterations):
                q = np.clip(seeds, model.lower, model.upper) if clip_initial else seeds
                damping = 1e-4 * np.eye(6, dtype=q.dtype)
                # The old independent solvers rebuilt the FK constants every step.
                for _ in range(iterations):
                    pos, rot, jp, ja = _batch_fk(np, model.chain, q)
                    jac = np.concatenate((jp, .25*ja), axis=1)
                    error = np.concatenate((p-pos, .25*(direction-rot[:, :, 2])), axis=1)
                    jt = jac.transpose(0, 2, 1)
                    dq = (jt @ np.linalg.solve(jac @ jt+damping, error[:, :, None]))[:, :, 0]
                    q = np.clip(q + np.clip(dq, -.15, .15), model.lower, model.upper)

                from Compute_Backend import _prepare_batch_chain
                for xp in (np, EmulatedCuPy()):
                    with patch("Compute_Backend._prepare_batch_chain", wraps=_prepare_batch_chain) as prepare:
                        actual = damped_axial_proposals(xp, model, seeds, p, direction,
                            iterations=iterations, clip_initial=clip_initial)
                    self.assertEqual(prepare.call_count, 1)
                    np.testing.assert_array_equal(actual, q)

    def test_axial_seed_recovery_cpu_refinement(self):
        model,rng=fixture()
        q=rng.uniform(-.5,.5,7)
        p,r,_,_=model.fk(q)
        b=backend()
        proposals=axial_gpu_seeds(model,p,r,[q+.02,q-.02],b)
        self.assertEqual(len(proposals),2)
        self.assertGreater(b.gpu_calls,0)
        for seed in proposals:
            self.assertTrue(np.all(seed>=model.lower) and np.all(seed<=model.upper))
            self.assertIsNotNone(model.solve(p,r,seed))

    def test_gpu_recovery_cannot_bypass_validator(self):
        model,_=fixture()
        p,r,_,_=model.fk(np.zeros(7))
        quat=Rotation.from_matrix(r).as_quat()
        t=SimpleNamespace(**dict(zip(("x","y","z","qx","qy","qz","qw"),[*p,*quat])))
        b=backend()
        with patch("Compute_Backend.get_backend",return_value=b):
            self.assertEqual(model.candidates([t],np.zeros(7),count=2,valid=lambda _:False),[])
        self.assertGreater(b.gpu_calls,0)

    def test_standard_screen_gpu_proposals_cpu_certified(self):
        from Standard_Workspace import screen
        from Robot1_Read_Only import fast_axial_solve
        model,_=fixture()
        q=np.array([.25,-.35,.1,.2,-.15,.25,.1])
        p,r,_,_=model.fk(q)
        points=[dict(nozzle=p*1000,quat=Rotation.from_matrix(r).as_quat()) for _ in range(12)]
        strokes=[dict(patch_id=1,points=points)]
        robots={"robot1":np.eye(4)}
        cpu=ComputeBackend("cpu",log=lambda _:None)
        expected=screen(model,strokes,np.eye(4),robots,backend=cpu)
        b=backend(); messages=[]
        # Simulate a difficult initial warm start, then use the real CPU FK
        # predictor on the CUDA seed and all subsequent points.
        def predictor(m,pos,orientation,seed,stop):
            if np.array_equal(seed,m.center): return None
            return fast_axial_solve(m,pos,orientation,seed,stop)
        with patch("Standard_Workspace.fast_axial_solve",side_effect=predictor):
            actual=screen(model,strokes,np.eye(4),robots,backend=b,progress=messages.append)
        self.assertEqual(actual,expected)
        self.assertEqual(actual["robot1"],[["IK_CANDIDATE"]*12])
        self.assertGreater(b.gpu_calls,0)
        self.assertTrue(any("CPU-refined GPU candidates=1" in line for line in messages))

    def test_standard_screen_rejected_gpu_proposal_preserves_cpu_fallback(self):
        from Standard_Workspace import screen
        model,_=fixture()
        points=[dict(nozzle=[10000.,0.,0.],quat=[0.,0.,0.,1.]) for _ in range(8)]
        strokes=[dict(patch_id=1,points=points)]
        b=backend()
        with patch("Standard_Workspace.fast_axial_solve",return_value=None), \
             patch.object(model,"solve",return_value=None) as solve, \
             patch("Standard_Workspace.axial_gpu_seed_batch",return_value=[np.zeros(7)]*8) as batch:
            actual=screen(model,strokes,np.eye(4),{"robot1":np.eye(4)},backend=b)
        self.assertEqual(actual["robot1"],[["UNRESOLVED"]*8])
        self.assertEqual(solve.call_count,16)
        batch.assert_called_once()

    def test_standard_screen_cuda_failure_falls_back_to_cpu(self):
        from Standard_Workspace import screen
        model,_=fixture()
        p,r,_,_=model.fk(model.center)
        strokes=[dict(patch_id=1,points=[dict(nozzle=p*1000,quat=Rotation.from_matrix(r).as_quat())]*8)]
        robots={"robot1":np.eye(4)}
        b=backend()
        with patch("Standard_Workspace.fast_axial_solve",return_value=None):
            expected=screen(model,strokes,np.eye(4),robots)
            with patch("Compute_Backend._batch_fk_prepared",side_effect=RuntimeError("CUDA unavailable")):
                actual=screen(model,strokes,np.eye(4),robots,backend=b)
        self.assertEqual(actual,expected)
        self.assertEqual(b.name,"CPU")

    def test_successful_cpu_search_does_not_use_gpu_recovery(self):
        model,_=fixture()
        p,r,_,_=model.fk(np.zeros(7))
        quat=Rotation.from_matrix(r).as_quat()
        t=SimpleNamespace(**dict(zip(("x","y","z","qx","qy","qz","qw"),[*p,*quat])))
        with patch("Compute_Backend.get_backend",side_effect=AssertionError("unexpected GPU recovery")):
            self.assertTrue(model.candidates([t],np.zeros(7),count=2))


if __name__=="__main__":
    unittest.main()
