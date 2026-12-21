"""Policy and acceptance contracts; no CUDA or ROS assumed."""
import unittest
import os
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
import numpy as np
from Surface_Dispatch import decide_surface,dispatch_surface,local_surface_candidate
from CuRobo_Surface_Admission import surface_context,selected_surface
from test_curobo_surface import tilted_fixture

class DispatchTests(unittest.TestCase):
    def context(self,n=101):
        _,node,targets,path,start=tilted_fixture(n)
        return node,targets,path,start,surface_context(node,targets)

    def test_cpu_preferred_for_smooth_surface_even_at_101_rows(self):
        _,_,_,_,ctx=self.context()
        decision=decide_surface(ctx)
        self.assertEqual(decision.order,("CPU","GPU"))
        self.assertLessEqual(decision.cpu_budget_s,2.)

    def test_difficult_graph_prefers_gpu(self):
        _,_,_,_,ctx=self.context()
        d=decide_surface(ctx,[dict(roll="adaptive",ik_rows=40,longest_prefix=1)])
        self.assertEqual(d.order,("GPU","CPU"))
        self.assertEqual(decide_surface(ctx,mode="gpu").order,("GPU","CPU"))
        self.assertEqual(decide_surface(ctx,mode="cpu").order,("CPU",))
        self.assertEqual(decide_surface(ctx,gpu_available=False).order,("CPU",))

    def test_small_anchored_gap_prefers_cpu_with_original_joints(self):
        node,targets,path,start,_=self.context(5)
        ctx=surface_context(node,targets,{i:(targets[i-1],path[i-1],.05,0.,0.) for i in (1,2,4,5)})
        d=decide_surface(ctx,[dict(roll="adaptive",ik_rows=0,longest_prefix=0)])
        self.assertEqual(d.order,("CPU","GPU"))
        c=local_surface_candidate(node,targets,ctx,start,d.cpu_budget_s)
        self.assertIsNotNone(c)
        for i in (1,2,4,5):np.testing.assert_allclose(c["joints"][i-1],path[i-1],atol=1e-12)
        self.assertEqual(len(selected_surface(node,targets,c,ctx)),5)

    def test_policy_uses_full_admission_callback_and_falls_back(self):
        _,_,_,_,ctx=self.context()
        cpu=Mock(return_value=None);gpu=Mock(return_value="certified")
        self.assertEqual(dispatch_surface(decide_surface(ctx),cpu,gpu),("certified","GPU",["CPU","GPU"]))
        cpu.return_value="certified CPU";gpu.reset_mock()
        self.assertEqual(dispatch_surface(decide_surface(ctx),cpu,gpu)[1],"CPU")
        gpu.assert_not_called()
        gpu.return_value=None
        self.assertEqual(dispatch_surface(decide_surface(ctx,mode="gpu"),cpu,gpu)[1],"CPU")

    def test_primary_cpu_first_skips_gpu_only_after_full_admission(self):
        from CuRobo_Primary import Primary
        node,targets,path,start,ctx=self.context(5)
        primary=Primary.__new__(Primary)
        primary.node=node;primary.session=Mock(owner=True);primary.log=Mock();primary.active=False
        candidate=dict(joints=path.tolist(),distances=[.05]*len(path))
        with patch.dict(os.environ,{"OPENARMX_COMPUTE_BACKEND":"auto"}), \
             patch.dict(sys.modules,{"Reachability_Search":NS(left_positions=lambda _:start.tolist())}), \
             patch("Surface_Dispatch.local_surface_candidate",return_value=candidate), \
             patch("CuRobo_Surface_Admission.try_surface_proposal",return_value=("passed","method")) as admit:
            self.assertEqual(primary.try_surface(None,targets,angles=[0.]),("passed","method"))
            admit.assert_called_once()
            primary.session.request.assert_not_called()
    def test_primary_gpu_error_still_runs_cpu_candidate(self):
        from CuRobo_Primary import Primary
        node,targets,path,start,ctx=self.context(5)
        primary=Primary.__new__(Primary)
        primary.node=node;primary.session=Mock(owner=True);primary.log=Mock();primary.active=False
        session=primary.session;session.request.side_effect=RuntimeError("CUDA error")
        candidate=dict(joints=path.tolist(),distances=[.05]*len(path))
        with patch.dict(os.environ,{"OPENARMX_COMPUTE_BACKEND":"auto"}), \
             patch.dict(sys.modules,{"Reachability_Search":NS(left_positions=lambda _:start.tolist())}), \
             patch("Surface_Dispatch.local_surface_candidate",return_value=candidate), \
             patch("CuRobo_Surface_Admission.try_surface_proposal",return_value=("passed","method")) as admit:
            self.assertEqual(primary.try_surface(None,targets,angles=[0.],
                diagnostics=[dict(roll="adaptive",ik_rows=0,longest_prefix=0)]),("passed","method"))
            admit.assert_called_once()
            session.close.assert_called_once()
            self.assertIsNone(primary.session)

    def test_local_budget_or_failed_ik_does_not_claim_partial_success(self):
        node,targets,path,start,ctx=self.context(5)
        with patch("Surface_Dispatch.solve_replacement",return_value=None):
            self.assertIsNone(local_surface_candidate(node,targets,ctx,start,1.))
        with patch("Surface_Dispatch.solve_replacement",side_effect=TimeoutError):
            self.assertIsNone(local_surface_candidate(node,targets,ctx,start,1.))

if __name__=="__main__":unittest.main()
