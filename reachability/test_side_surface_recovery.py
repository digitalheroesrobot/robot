"""Offline regressions: side-only common-axis recovery and fixed slot."""
from types import SimpleNamespace as N
from unittest.mock import patch
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from Side_Surface_Recovery import common_axis_candidates, side_recovery_window
from Waypoint_Alternatives import SurfaceConstraint
from Fixed_X_Dynamics import recover_side_surface, _robot3_side
from Painting_Timing import PlanRejected


class Model:
    lower=np.full(7,-2.)
    upper=np.full(7,2.)
    def solve(self,p,r,seed):
        return np.r_[p,Rotation.from_matrix(r).as_rotvec(),0.],0.,0.,0.
    def fk(self,q):
        jp=np.zeros((3,7));jp[:,:3]=np.eye(3)
        return np.asarray(q[:3]),Rotation.from_rotvec(q[3:6]).as_matrix(),jp,np.zeros((3,7))


class SideRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.m=Model()
        self.hits=np.column_stack([np.zeros(7),np.zeros(7),np.linspace(.2,.26,7)])
        rotations=Rotation.from_rotvec(np.column_stack([np.zeros(7),np.deg2rad([-12,-8,-4,0,4,8,12]),np.zeros(7)]))
        self.ref=np.column_stack([self.hits-.05*rotations.as_matrix()[:,:,2],rotations.as_quat()])
        self.targets=[N(row_index=i,**dict(zip("x y z qx qy qz qw".split(),p)))
                      for i,p in enumerate(self.ref)]
        self.constraints={i:SurfaceConstraint((0.,0.,.05),.05,.05,"PICKED_SURFACE") for i in range(7)}
        self.seed=np.array([self.m.solve(p[:3],r,np.zeros(7))[0] for p,r in zip(self.ref,rotations.as_matrix())])
        self.node=N(args=N(fixed_x_paint_speed_mm_s=50.,fixed_x_min_paint_speed_mm_s=50.,
                           fixed_x_max_tilt_deg=45.,orientation_limit_deg=180.),
                    fixed_x_side_windows={i:2. for i in range(7)},
                    alternative_constraints=self.constraints,MAX_CARTESIAN_JUMP_RAD=.26,
                    check_stop=lambda:None,get_logger=lambda:N(info=lambda _:None))
        self.limits=(self.m,np.full(7,5.),np.full(7,10.),np.full(7,np.inf))

    def test_every_surface_hit_and_distance_preserved(self):
        q,p,d=next(common_axis_candidates(self.m,self.targets,self.ref,self.seed,self.constraints,45.,180.,.26))
        np.testing.assert_allclose(d,.05)
        np.testing.assert_allclose(p[:,:3]+d[:,None]*Rotation.from_quat(p[:,3:]).as_matrix()[:,:,2],self.hits,atol=1e-9)
        self.assertEqual(len(q),len(self.targets))
        np.testing.assert_allclose(Rotation.from_quat(p[:,3:]).as_matrix()[:,:,2],
                                   np.tile([0.,0.,1.],(len(q),1)),atol=1e-9)

    def test_tilt_limit_rejects_common_axis_if_no_direction_allowed(self):
        self.assertEqual(list(common_axis_candidates(self.m,self.targets,self.ref,self.seed,self.constraints,5.,180.,.26)),[])

    def test_only_complete_side_rows_and_fixed_speed_enabled(self):
        self.assertEqual(side_recovery_window(self.node,self.targets),2.)
        self.node.fixed_x_hole_rows={3}
        self.assertIsNone(side_recovery_window(self.node,self.targets))
        self.node.fixed_x_hole_rows=set()
        self.node.fixed_x_internal_rows={0}
        self.assertIsNone(side_recovery_window(self.node,self.targets))
        self.node.fixed_x_internal_rows=set()
        self.node.args.fixed_x_min_paint_speed_mm_s=30.
        self.assertIsNone(side_recovery_window(self.node,self.targets))
        self.node.args.fixed_x_min_paint_speed_mm_s=50.
        self.node.fixed_x_side_windows.pop(0)
        self.assertIsNone(side_recovery_window(self.node,self.targets))

    def test_numerical_candidate_cannot_bypass_live_validation(self):
        with patch("Fixed_X_Dynamics._live_smoothed_candidate",side_effect=PlanRejected("collision")) as live:
            self.assertIsNone(recover_side_surface(self.node,None,self.targets,self.ref,self.seed,self.limits,.05))
            self.assertGreater(live.call_count,0)

    def test_exact_speed_and_actual_slot_required_after_live_check(self):
        candidate=(None,None,None,"SURFACE")
        def live(*args,**kwargs):
            self.node._fixed_x_timing_profile=dict(duration_s=1.4,min_cruise_mm_s=50.,max_cruise_mm_s=50.)
            return candidate
        with patch("Fixed_X_Dynamics._live_smoothed_candidate",side_effect=live):
            self.assertIs(recover_side_surface(self.node,None,self.targets,self.ref,self.seed,self.limits,.05),candidate)
        self.node.fixed_x_side_windows={i:.1 for i in range(7)}
        with patch("Fixed_X_Dynamics._live_smoothed_candidate") as check:
            self.assertIsNone(recover_side_surface(self.node,None,self.targets,self.ref,self.seed,self.limits,.05))
            check.assert_not_called()

    def test_arc_retiming_only_for_robot3_explicit_side_rows(self):
        ids=[t.row_index for t in self.targets]
        self.assertFalse(_robot3_side(self.m,self.node,ids))
        self.m.names=[f"openarmx_robot3_left_joint{i}" for i in range(1,8)]
        self.assertTrue(_robot3_side(self.m,self.node,ids))
        self.node.fixed_x_hole_rows={ids[0]}
        self.assertFalse(_robot3_side(self.m,self.node,ids))
        self.node.fixed_x_hole_rows=set()
        self.node.fixed_x_side_windows.pop(ids[0])
        self.assertFalse(_robot3_side(self.m,self.node,ids))

    def test_robot3_common_axis_uses_paint_only_slot_but_still_checks_live_dynamics(self):
        self.m.names=[f"openarmx_robot3_left_joint{i}" for i in range(1,8)]
        candidate=(None,None,None,"SURFACE")
        def live(*args,**kwargs):
            self.node._fixed_x_timing_profile=dict(duration_s=3.,min_cruise_mm_s=50.,max_cruise_mm_s=50.)
            return candidate
        with patch("Fixed_X_Dynamics._live_smoothed_candidate",side_effect=live) as check:
            self.assertIs(recover_side_surface(self.node,None,self.targets,self.ref,self.seed,self.limits,.05),candidate)
            self.assertGreater(check.call_count,0)
        self.node.fixed_x_side_windows={i:.1 for i in range(7)}
        with patch("Fixed_X_Dynamics._live_smoothed_candidate") as check:
            self.assertIsNone(recover_side_surface(self.node,None,self.targets,self.ref,self.seed,self.limits,.05))
            check.assert_not_called()

    def test_bridge_preserves_explicit_side_and_legacy_provenance(self):
        import csv
        import sys
        from pathlib import Path
        from tempfile import TemporaryDirectory
        app=Path(__file__).resolve().parents[1]/"openarmx-painting-robot"
        if app.is_dir():
            sys.path.insert(0,str(app))
        from core import trajectory_reachability as bridge
        base=dict(nozzle_point_product=[0,0,0],surface_point_product=[0,0,50],
                  quaternion_product_xyzw=[0,0,0,1],group_id=1)
        rows=[dict(base,_atx_side_source_group=1,_atx_window_s=2.),
              dict(base,group_id=2),dict(base,group_id=3,_hole_route=True)]
        class Captured(Exception): pass
        def capture(command,**kwargs):
            with open(command[command.index("--input-csv")+1]) as stream:
                records=list(csv.DictReader(stream))
            self.assertEqual([r["route_method"] for r in records],["SIDE_SURFACE","SURFACE","HOLE"])
            self.assertEqual(float(records[0]["side_window_s"]),2.)
            self.assertEqual(records[1]["side_window_s"],"")
            self.assertEqual(records[2]["side_window_s"],"")
            raise Captured
        with TemporaryDirectory() as directory:
            for name in ("Config.py","Main.py","Cartesian_Analysis.py"):
                (Path(directory)/name).touch()
            with patch.object(bridge.subprocess,"Popen",side_effect=capture):
                with self.assertRaises(Captured):
                    bridge.analyze_interactive_trajectory(rows,np.eye(4),"mm",directory,
                        robot_product_transform=np.eye(4),working_distance_mm=50.,
                        product_world_x_m=.845,world_x_robot_direction=[1.,0.,0.],
                        fixed_x_filter=True)

    def test_no_fallback_for_legacy_or_mixed_surface_strokes(self):
        self.node.fixed_x_side_windows={}
        with patch("Side_Surface_Recovery.common_axis_candidates") as generate:
            self.assertIsNone(recover_side_surface(self.node,None,self.targets,self.ref,self.seed,self.limits,.05))
            generate.assert_not_called()


if __name__=="__main__":
    unittest.main()
