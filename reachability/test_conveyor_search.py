import csv
from dataclasses import dataclass, asdict
import importlib.util
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from Conveyor_Search import (exact_geometry_interval, launch_offsets,
                             relative_times, schedule_groups, search_group, plan_next_valve,
                             settings_from_rows, shifted_group)
from World_X_Search import WorldXContext

SPEED_M_S=.030
MOTION=dict(speed_m_s=SPEED_M_S,step_m=.005,max_travel_m=1.5)


@dataclass
class Target:
    row_index: int
    x: float
    y: float = 0.
    z: float = 0.
    qx: float = 0.
    qy: float = 0.
    qz: float = 0.
    qw: float = 1.
    group_id: str = "1"


class Model:
    lower = np.array([-1.])
    upper = np.array([1.])
    chain = [(np.zeros(3), np.eye(3), 0, np.array([0.,0.,1.])),
             (np.array([1.,0.,0.]), np.eye(3), None, None)]
    def seeds(self, current, count):
        return [np.array(current)]
    def solve(self, p, r, seed):
        if np.linalg.norm(p) > 1. or p[0] < .1:
            return None
        return np.array([p[0]]), 0., 0., 0.
    def checked_samples(self, targets, path, stop):
        stop()
        return True


class ConveyorTests(unittest.TestCase):
    def setUp(self):
        self.model = Model()
        self.context = WorldXContext(.59, (1.,0.,0.))
        self.targets = [Target(1,.095), Target(2,.110)]
        self.options = dict(seed_count=1, budget_s=2., candidate_budget_s=.1,**MOTION)

    def test_geometric_duration_uses_speed_and_spacing_not_csv_timestamp(self):
        np.testing.assert_allclose(relative_times(self.targets,.15,.005),[0.,.1])
        np.testing.assert_allclose(relative_times([Target(1,0),Target(2,.001)],.15,.005),[0.,1/150])
        np.testing.assert_allclose(relative_times([Target(1,0),Target(2,0)],.15,.005),[0.,1/30])
        with self.assertRaises(ValueError):
            relative_times(self.targets,0,.005)

    def test_translation_in_robot_frame_and_quaternion_preserved(self):
        moved = shifted_group(self.targets,[1.,2.],[-1.,0.,0.],SPEED_M_S)
        np.testing.assert_allclose([t.x for t in moved],[.065,.05])
        self.assertEqual([t.qw for t in moved],[1.,1.])
        self.assertEqual(self.targets[0].x,.095)
        with self.assertRaises(ValueError):
            shifted_group(self.targets,[0.,-1.],[1.,0.,0.],SPEED_M_S)

    def test_5mm_search_is_future_only_and_respects_end(self):
        np.testing.assert_allclose(list(launch_offsets(-.1,.019,.1,1.5,speed_m_s=.03,step_m=.005)),[.003,.005,.010,.015,.019])
        self.assertEqual(list(launch_offsets(-.1,-.01,0.,1.5,speed_m_s=.03,step_m=.005)),[])
        self.assertEqual(list(launch_offsets(0.,.2,10.,1.5,speed_m_s=.03,step_m=.005)),[])

    def test_common_geometry_accounts_for_motion_during_group(self):
        interval = exact_geometry_interval(self.model, [Target(1,.9),Target(2,.9)],
                                           [0.,2.], [1.,0.,0.],SPEED_M_S)
        self.assertAlmostEqual(interval[1],.04)
        self.assertIsNone(exact_geometry_interval(self.model,[Target(1,0,2.)],[0.],[1.,0.,0.],SPEED_M_S))

    def test_moving_candidate_has_correct_times_x_and_preserves_group(self):
        group,status=search_group(self.model,self.targets,self.context,[.095],0.,
                                  .15,.005,[1.],**self.options)
        self.assertEqual(status,"KINEMATIC_PREVIEW_ONLY")
        self.assertEqual(group.row_indices,[1,2])
        self.assertAlmostEqual(group.world_x_m[0],.595)
        self.assertAlmostEqual(group.world_x_m[1],.598)
        self.assertAlmostEqual(group.times_s[1]-group.times_s[0],.1)
        self.assertAlmostEqual(group.targets[1].x,.118)
        self.assertAlmostEqual(group.world_x_m[1]-group.world_x_m[0],SPEED_M_S*.1)

    def test_velocity_limit_rejects_fast_joint_motion(self):
        group,status=search_group(self.model,self.targets,self.context,[.095],0.,
                                  .15,.005,[.05],**(self.options|dict(max_travel_m=.02)))
        self.assertIsNone(group)
        self.assertEqual(status,"NO_TIMED_IK_CANDIDATE_FOUND")

    def test_missing_forward_window_is_not_a_backward_move(self):
        # Moving +X can never reach the negative displacement required.
        group,status=search_group(self.model,[Target(1,1.1)],self.context,[0.],0.,
                                  .15,.005,[1.],**self.options)
        self.assertIsNone(group)
        self.assertEqual(status,"NO_FORWARD_WINDOW_BEFORE_SEARCH_HORIZON")

    def test_all_groups_scheduled_sequentially_and_failure_blocks_rest(self):
        next_group=[Target(3,.13,group_id="2"),Target(4,.14,group_id="2")]
        groups,fail=schedule_groups(self.model,[self.targets,next_group],self.context,[.095],
                                    .15,.005,[1.],seed_count=1,**MOTION)
        self.assertFalse(fail)
        self.assertEqual(len(groups),2)
        self.assertGreater(groups[1].times_s[0],groups[0].times_s[-1])
        self.assertGreater(groups[1].world_x_m[0],groups[0].world_x_m[-1])
        groups,fail=schedule_groups(self.model,[self.targets,[Target(5,0,2,group_id="2")],next_group],
                                    self.context,[.095],.15,.005,[1.],seed_count=1,**MOTION)
        self.assertEqual(len(groups),1)
        self.assertEqual(fail[0][-1],"NO_COMPLETE_GEOMETRIC_WINDOW")
        self.assertEqual(fail[1][-1],"NOT_PLANNED_AFTER_FAILED_GROUP")

    def test_future_valve_entry_does_not_reverse_conveyor(self):
        reference=WorldXContext(.59,(-1.,0.,0.))
        targets=[Target(1,.05),Target(2,.045)]
        groups,failures,entry,mode=plan_next_valve(
            self.model,[targets],reference,[.3],.15,.005,[1.],seed_count=1,speed_m_s=.03,step_m=.005,x_limits=(.34,1.84))
        self.assertFalse(failures)
        self.assertEqual(mode,"FUTURE_VALVE_EARLIER_ENTRY")
        self.assertLess(entry,reference.current_x)
        self.assertGreaterEqual(groups[0].times_s[0],0.)
        self.assertAlmostEqual(groups[0].world_x_m[0],entry+SPEED_M_S*groups[0].times_s[0])
        self.assertGreater(groups[0].world_x_m[1],groups[0].world_x_m[0])
        self.assertAlmostEqual(groups[0].targets[0].x,
                               targets[0].x-(groups[0].world_x_m[0]-reference.current_x))

    def test_stop_and_timing_metadata(self):
        def stop():
            raise InterruptedError
        with self.assertRaises(InterruptedError):
            search_group(self.model,self.targets,self.context,[.095],0.,.15,.005,[1.],stop=stop,**MOTION)
        row={"conveyor_paint_speed_m_s":".15","conveyor_spacing_m":".005",
             "conveyor_speed_m_s":"0","conveyor_x_min_m":"0",
             "conveyor_x_max_m":"1","conveyor_step_m":".002"}
        self.assertEqual(settings_from_rows([row,row]),(.15,.005,0.,0.,1.,.002))
        self.assertIsNone(settings_from_rows([{}]))
        with self.assertRaises(ValueError):
            settings_from_rows([row,{**row,"conveyor_spacing_m":".01"}])

    def test_configured_speed_and_stationary_group_schedule(self):
        targets=[Target(1,.11),Target(2,.125)]
        next_group=[Target(3,.13,group_id="2"),Target(4,.145,group_id="2")]
        for speed in (0., .0125, .045):
            groups,fail,entry,mode=plan_next_valve(
                self.model,[targets,next_group],self.context,[.11],.15,.005,[1.],
                seed_count=1,speed_m_s=speed,step_m=.002,x_limits=(.5,.8))
            self.assertFalse(fail)
            self.assertEqual(len(groups),2)
            self.assertGreater(groups[1].times_s[0],groups[0].times_s[-1])
            for group in groups:
                np.testing.assert_allclose(group.world_x_m,entry+speed*np.array(group.times_s))
            if speed==0:
                self.assertEqual(entry,self.context.current_x)
                self.assertEqual(mode,"CURRENT_X")
                self.assertEqual(groups[0].targets[0].x,targets[0].x)
        groups,fail,entry,mode=plan_next_valve(
            self.model,[self.targets],self.context,[.095],.15,.005,[1.],
            seed_count=1,speed_m_s=0.,step_m=.002,x_limits=(.5,.8))
        self.assertFalse(groups)
        self.assertTrue(fail)
        self.assertEqual(entry,self.context.current_x)

    def test_csv_original_schema_and_separate_analysis_metadata(self):
        bridge_path=Path(__file__).resolve().parents[1]/"openarmx-painting-robot/core/trajectory_reachability.py"
        spec=importlib.util.spec_from_file_location("conveyor_bridge",bridge_path)
        bridge=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)
        group,_=search_group(self.model,self.targets,self.context,[.095],0.,.15,.005,[1.],**self.options)
        preview=dict(status="TIMED_KINEMATIC_PREVIEW",analysis_only=True,
                     collision_status="MOVING_SCENE_NOT_VALIDATED",failures=[],
                     groups=[asdict(group)],input_count=2,conveyor_speed_mm_s=30.,painting_speed_mm_s=150.,
                     entry_world_x_m=.59,entry_mode="CURRENT_X")
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"preview.csv"
            with self.assertRaises(ValueError):
                bridge.write_conveyor_preview_csv(path,{**preview,"input_count":3},"robot1")
            self.assertFalse(path.exists())
            with self.assertRaises(ValueError):
                bridge.write_conveyor_preview_csv(path,{**preview,"status":"INCOMPLETE"},"robot1")
            self.assertFalse(path.exists())
            bridge.write_conveyor_preview_csv(path,preview,"robot1")
            with path.open() as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual(len(rows),2)
            self.assertEqual(list(rows[0]),["t","x","y","z","qx","qy","qz","qw","group_id"])
            self.assertAlmostEqual(float(rows[-1]["t"])-float(rows[0]["t"]),.1)
            import json
            audit=json.loads(Path(str(path)+".analysis.json").read_text())
            self.assertTrue(audit["analysis_only"])
            self.assertEqual(audit["collision_status"],"MOVING_SCENE_NOT_VALIDATED")


if __name__ == "__main__":
    unittest.main()

