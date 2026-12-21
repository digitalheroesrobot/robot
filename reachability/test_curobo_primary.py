"""CPU-only contract tests for the experimental GPU-first planner."""
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock,patch

import numpy as np
from scipy.spatial.transform import Rotation

from CuRobo_Primary import Primary,transfer_knots
from AT3_Proposal import exact_path,try_proposal
from test_axial_ik import make_model
from test_at3_optimizer import EarlyRejectionTests
from Fixed_X_Analysis import run_fixed_x
from core.at3_curobo import Session


class PrimaryTests(unittest.TestCase):
    def setUp(self):
        self.model=make_model()
        self.q=np.array([-.2,-.5,.2,.7,.1,.1,.2])
        self.qs=np.stack([self.q,self.q+np.array([.001,0,0,0,0,0,0])])
        self.targets=[]
        for i,q in enumerate(self.qs,1):
            p,r,*_=self.model.fk(q)
            x,y,z=p;qx,qy,qz,qw=Rotation.from_matrix(r).as_quat()
            self.targets.append(NS(row_index=i,group_id=1,x=x,y=y,z=z,qx=qx,qy=qy,qz=qz,qw=qw))
        self.hints={str(i+1):q.tolist() for i,q in enumerate(self.qs)}

    def test_transfer_requires_bounds_and_exact_endpoints(self):
        a,b=self.qs
        np.testing.assert_allclose(transfer_knots(self.model,a,b,self.qs)[[0,-1]],[a,b])
        self.assertIsNone(transfer_knots(self.model,a,b,[a,a]))
        self.assertIsNone(transfer_knots(self.model,a,b,[a,[10]*7,b]))
        self.assertIsNone(transfer_knots(self.model,a,b,[a,[float("nan")]*7,b]))
        self.assertIsNone(transfer_knots(self.model,a,b,None))

    def test_roll_candidate_preserves_original_surface_target(self):
        for target in self.targets:
            q=Rotation.from_quat([target.qx,target.qy,target.qz,target.qw])*Rotation.from_euler("z",-30,degrees=True)
            target.qx,target.qy,target.qz,target.qw=q.as_quat()
        self.assertIsNone(exact_path(self.model,self.targets,self.hints,.26))
        result=exact_path(self.model,self.targets,self.hints,.26,[30,30])
        self.assertIsNotNone(result);self.assertEqual([x[1] for x in result],[30.,30.])
        node=Mock(axial_model=self.model,MAX_CARTESIAN_JUMP_RAD=.26,args=NS(orientation_limit_deg=20))
        self.assertIsNone(try_proposal(node,None,self.targets,self.hints,rolls=[30,30]))
        node.sampled_axial_stroke.assert_not_called()

    def test_gpu_stroke_requires_original_preflight_and_preserves_fallback(self):
        primary=Primary.__new__(Primary)
        primary.node=Mock(args=NS(orientation_limit_deg=30,orientation_step_deg=15,max_candidates=24))
        primary.session=Mock()
        primary.log=Mock();primary.active=False;primary.pose=None
        primary.session.request.return_value=dict(candidates=[dict(joints=self.qs.tolist(),rolls=[0.,0.],
            method="CUROBO_CONSTANT_ROLL")],seconds=.01,diagnostics=[],cartesian_seeds=[])
        fake=NS(left_positions=lambda x:self.q.tolist())
        with patch.dict(sys.modules,{"Reachability_Search":fake}),patch("CuRobo_Primary.try_proposal",return_value=None) as validate:
            self.assertIsNone(primary.try_stroke(None,self.targets))
            self.assertEqual(validate.call_count,2)
            self.assertEqual(primary.session.request.call_args_list[0].kwargs["rolls"],[0.])
            self.assertEqual(primary.session.request.call_args_list[1].kwargs["rolls"],[0.,15.,-15.,30.,-30.])
        self.assertFalse(primary.active)
        sentinel=("validated","method")
        with patch.dict(sys.modules,{"Reachability_Search":fake}),patch("CuRobo_Primary.try_proposal",return_value=sentinel):
            self.assertEqual(primary.try_stroke(None,self.targets),sentinel)
        self.assertFalse(primary.active)

    def test_missing_or_failed_gpu_returns_to_original(self):
        primary=Primary.__new__(Primary)
        primary.node=Mock(args=NS(orientation_limit_deg=30,orientation_step_deg=15,max_candidates=24))
        primary.session=Mock(owner=True);session=primary.session
        primary.log=Mock();primary.active=False;primary.pose=None
        session.request.side_effect=RuntimeError("CUDA error")
        with patch.dict(sys.modules,{"Reachability_Search":NS(left_positions=lambda x:self.q.tolist())}):
            self.assertIsNone(primary.try_stroke(None,self.targets))
        session.close.assert_called_once()
        self.assertIsNone(primary.session)

    def test_borrowed_session_does_not_close_owner_and_rejects_model_mismatch(self):
        import json
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/"config.json").write_text(json.dumps({"robot_description":"live"}))
            (folder/"worker.json").write_text(json.dumps({"pid":os.getpid()}))
            s=Session.attach(folder,"live",lambda _:None,lambda:False)
            s.close()
            self.assertTrue(folder.exists())
            self.assertFalse((folder/"shutdown").exists())
            with self.assertRaises(ValueError):Session.attach(folder,"different",lambda _:None,lambda:False)

    def test_unique_response_identity(self):
        s=Session.__new__(Session)
        s.write=Mock();s.wait=Mock(return_value={"result":{"joints":[]}})
        s.request("ik");s.request("ik")
        ids=[call.args[1]["token"] for call in s.write.call_args_list]
        self.assertNotEqual(*ids)
        self.assertEqual([call.args[0] for call in s.wait.call_args_list],[i+".result" for i in ids])

    def test_gpu_rank_quality_breaks_ties_without_removing_candidates(self):
        s=Mock();s.request.return_value={"counts":[1,1,0],"distances":[2.,.1,0.],"seconds":.05}
        xs=[-.2,.1,0.]
        ranked,_=Session.rank(s,np.zeros((2,3)),np.stack([np.eye(3)]*2),xs,
                              0.,np.array([1.,0.,0.]),[])
        self.assertEqual(ranked,[.1,-.2,0.])

    def test_fixed_x_falls_back_after_failed_gpu(self):
        with TemporaryDirectory() as tmp:
            n=EarlyRejectionTests().node(tmp)
            n.args.fixed_x_paint_speed_mm_s=150.
            n._curobo_primary_enabled=True
            n.curobo_complete_candidate.return_value=None
            with patch("Fixed_X_Analysis.geometry_diagnostics",return_value={"outside":False}), \
                 patch("Fixed_X_Candidates.choose_certified",return_value=(None,None,"no path")) as cpu:
                self.assertFalse(run_fixed_x(n,[self.targets],EarlyRejectionTests.Stop))
                n.curobo_complete_candidate.assert_called_once()
                cpu.assert_called_once()
            n.record_stroke.assert_not_called()


if __name__=="__main__":unittest.main()
