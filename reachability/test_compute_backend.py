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
                             axial_gpu_seeds, _batch_fk, configured_mode)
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


    def test_gpu_first_axial_still_requires_cpu_validity(self):
        model,_=fixture()
        p,r,_,_=model.fk(np.zeros(7))
        target=SimpleNamespace(**dict(zip(("x","y","z","qx","qy","qz","qw"),[*p,*Rotation.from_matrix(r).as_quat()])))
        b=backend()
        with patch("Compute_Backend.get_backend",return_value=b):
            self.assertEqual(model.candidates([target],np.zeros(7),count=2,
                valid=lambda _:False,gpu_first=True),[])
        self.assertGreater(b.gpu_calls,0)

    def test_gpu_cone_shortlist_preserves_cpu_decisions(self):
        from Compute_Backend import cone_proposal_mask
        from core.fast_paint_coverage import cone_hit_indices
        from scipy.spatial import cKDTree
        rng=np.random.default_rng(31)
        points=rng.uniform(-100,100,(12000,3))
        points[:4]=[[0,0,0],[0,0,100],[50,0,100],[50+1e-10,0,100]]
        axis=np.array([0.,0.,1.]); tangent=.5
        b=backend()
        broad=cone_proposal_mask(points,axis,tangent,100.,b)
        axial=points[:,2]; length=np.linalg.norm(points,axis=1)
        exact=(axial>0)&(axial<=100.)&(np.maximum(0.,length**2-axial**2)<=(axial*tangent)**2)
        self.assertTrue(np.all(broad[exact]))
        self.assertGreater(b.gpu_calls,0)
        normals=np.broadcast_to([0.,0.,-1.],points.shape)
        surface=SimpleNamespace(visible=lambda origin,targets:np.ones(len(targets),bool))
        args=(np.zeros(3),axis,points,np.arange(len(points)),normals,cKDTree(points),
              np.zeros(len(points),bool),tangent,100.,200.,surface,lambda:None)
        with patch("core.fast_paint_coverage.get_backend",return_value=ComputeBackend("cpu",log=lambda _:None)):
            cpu=cone_hit_indices(*args)
        with patch("core.fast_paint_coverage.get_backend",return_value=b):
            gpu=cone_hit_indices(*args)
        np.testing.assert_array_equal(cpu,gpu)

    def test_standard_screen_gpu_proposals_cpu_certified(self):
        from Standard_Workspace import screen
        from Painting_Workspace import fast_axial_solve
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
            with patch("Compute_Backend._batch_fk",side_effect=RuntimeError("CUDA unavailable")):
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
