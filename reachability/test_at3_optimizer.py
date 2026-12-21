"""Headless tests of AT3 numerical prioritization and rejection contract."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as M
import unittest
from unittest.mock import Mock, patch

import numpy as np
from AT3_Ranking import rank_positions, probe_indices
from Compute_Backend import ComputeBackend
from Fixed_X_Analysis import run_fixed_x
from test_axial_ik import make_model


class RankingTests(unittest.TestCase):
    def test_rank_preserves_all_x_and_prioritizes_good_fit(self):
        model=make_model()
        joints=np.array([-.2,-.5,.2,.7,.1,.1,.2])
        p,r,*_=model.fk(joints)
        positions=np.stack([p,p])
        orientations=np.stack([r,r])
        candidates=[10.,0.,-10.,.001]
        backend=ComputeBackend("cpu",log=lambda _:None)
        ranked,info=rank_positions(model,joints,positions,orientations,candidates,0.,
            [1.,0.,0.],backend,budget_s=60.)
        self.assertCountEqual(ranked,candidates)
        self.assertCountEqual(ranked[:2],[0.,.001])
        self.assertEqual(info["ranked"],4)

    def test_budget_and_cancel_never_discard_candidates(self):
        m=make_model(); candidates=[.1,.3,.2]
        backend=ComputeBackend("cpu",log=lambda _:None)
        args=(m,m.center,np.zeros((2,3)),np.stack([np.eye(3)]*2),candidates,0.,
              [1.,0.,0.],backend)
        self.assertEqual(rank_positions(*args,budget_s=0.)[0],candidates)
        self.assertEqual(rank_positions(*args,stopped=lambda:True)[0],candidates)

    def test_emulated_gpu_matches_cpu_and_falls_back(self):
        from test_compute_backend import backend
        model=make_model(); p,r,*_=model.fk(model.center)
        args=(model,model.center,np.stack([p]*2),np.stack([r]*2),[-.1,.1,0.],0.,[1.,0.,0.])
        cpu=ComputeBackend("cpu",log=lambda _:None)
        gpu=backend()
        expected=rank_positions(*args,cpu,budget_s=60.)[0]
        self.assertEqual(rank_positions(*args,gpu,budget_s=60.)[0],expected)
        self.assertGreater(gpu.gpu_calls,0)
        gpu=backend()
        original=__import__("Compute_Backend")._batch_fk_prepared
        def broken(xp,*a):
            if xp is not np: raise RuntimeError("Device unavailable")
            return original(xp,*a)
        with patch("Compute_Backend._batch_fk_prepared",side_effect=broken):
            self.assertEqual(rank_positions(*args,gpu,budget_s=60.)[0],expected)
        self.assertEqual(gpu.name,"CPU")

    def test_failed_rows_and_endpoints_sampled(self):
        ids=probe_indices(100,[11,12,13,14,15])
        self.assertIn(0,ids);self.assertIn(99,ids)
        self.assertIn(11,ids);self.assertIn(15,ids)
        self.assertLessEqual(len(ids),8)

    def test_neighbor_seeds_on_cpu(self):
        model=make_model()
        p,r,*_=model.fk(model.center)
        backend=ComputeBackend("cpu",log=lambda _:None)
        xs=list(np.linspace(-.1,.1,10))
        ranked,info=rank_positions(model,model.center,np.stack([p]*2),np.stack([r]*2),
            xs,0.,[1.,0.,0.],backend,budget_s=60.)
        self.assertCountEqual(ranked,xs)
        self.assertGreater(info["warm_seeds"],0)
        self.assertEqual(backend.cpu_calls,2)


class EarlyRejectionTests(unittest.TestCase):
    class Stop(Exception): pass

    def node(self,tmp,complete_only=True):
        node=Mock()
        node.args=M(at3_complete_only=complete_only,report_csv=str(Path(tmp)/"report.csv"),
                    fixed_x_max_tilt_deg=10.,fixed_x_paint_speed_mm_s=None,fixed_x_candidate_cache=None)
        node.world_x_context=M(current_x=.5)
        node.conveyor_settings=None
        node.current_state.return_value=np.zeros(7)
        node.load_axial_model.return_value=make_model()
        node.fixed_x_internal_rows=set()
        return node

    def test_irreversible_failure_skips_further_strokes_only_in_at3(self):
        strokes=[[M(row_index=i,group_id=1) for i in range(1,9)],
                 [M(row_index=i,group_id=2) for i in range(9,11)]]
        with TemporaryDirectory() as tmp:
            n=self.node(tmp)
            with patch("Fixed_X_Analysis.geometry_diagnostics",return_value={"outside":False}), \
                 patch("Fixed_X_Analysis.try_local",return_value=(None,"NO_PATH")) as trial:
                self.assertFalse(run_fixed_x(n,strokes,self.Stop))
                self.assertEqual(trial.call_count,1)
                n.record_stroke.assert_not_called()
                rejected=json.loads(Path(n.args.report_csv+".at3-rejection.json").read_text())
                self.assertEqual(rejected["input_count"],10)
                self.assertEqual(rejected["failed_indices"],list(range(8)))
                self.assertEqual(rejected["pass_count"],0)
            # Original AT2 still runs subdivision when the full stroke fails.
            n=self.node(tmp,False)
            with patch("Fixed_X_Analysis.geometry_diagnostics",return_value={"outside":False}), \
                 patch("Fixed_X_Analysis.try_local",side_effect=[(None,"NO_PATH"), self.Stop()]) as trial:
                self.assertFalse(run_fixed_x(n,strokes,self.Stop))
                self.assertEqual(trial.call_count,2)

    def test_geometry_rejection_stops_before_any_planning(self):
        with TemporaryDirectory() as tmp:
            n=self.node(tmp)
            strokes=[[M(row_index=i,group_id=1) for i in range(1,4)]]
            with patch("Fixed_X_Analysis.geometry_diagnostics",side_effect=[{"outside":False},
                    {"outside":True},{"outside":False}]), \
                 patch("Fixed_X_Analysis.format_geometry_rejection",return_value="outside"), \
                 patch("Fixed_X_Analysis.try_local") as trial:
                self.assertFalse(run_fixed_x(n,strokes,self.Stop))
                trial.assert_not_called()
                self.assertEqual(json.loads(Path(n.args.report_csv+".at3-rejection.json").read_text())["failed_indices"],[1])


if __name__=="__main__":
    unittest.main()
