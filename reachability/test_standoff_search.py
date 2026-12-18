"""Offline tests of working-distance policy and repeated corrections."""
from dataclasses import dataclass
from pathlib import Path
import importlib.util
import math
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from Standoff_Search import distance_bounds, offset_candidates, shifted_targets, probe_indices

@dataclass
class Target:
    x: float = 0.
    y: float = 0.
    z: float = 0.
    qx: float = 0.
    qy: float = 0.
    qz: float = 0.
    qw: float = 1.

class StandoffTests(unittest.TestCase):
    def test_minimum_sixty_percent(self):
        self.assertAlmostEqual(distance_bounds([{}],200)[1],.08)
        self.assertAlmostEqual(distance_bounds([{}],50)[1],0.)

    def test_ui_cap_cannot_be_overridden_by_cli(self):
        self.assertEqual(distance_bounds([{"working_distance_mm":"200","max_standoff_advance_m":"0"}],1000)[1],0)
        self.assertAlmostEqual(distance_bounds([{"working_distance_mm":"200","max_standoff_advance_m":".015"}])[1],.015)
        self.assertAlmostEqual(distance_bounds([{"working_distance_mm":"50","max_standoff_advance_m":".1"}])[1],0.)

    def test_absolute_floor_and_sixty_percent(self):
        self.assertAlmostEqual(distance_bounds([{}],75)[1],.025)
        self.assertAlmostEqual(distance_bounds([{}],100)[1],.04)
        self.assertAlmostEqual(distance_bounds([{}],200)[1],.08)
        rows = [{"working_distance_mm":"75", "max_standoff_advance_m":".03",
                 "recorded_standoff_m":".05"}]
        self.assertEqual(distance_bounds(rows)[1],0.)
        rows[0]["recorded_standoff_m"] = ".055"
        self.assertAlmostEqual(distance_bounds(rows)[1],.005)
        rows[0]["recorded_standoff_m"] = ".049"
        with self.assertRaises(ValueError):
            distance_bounds(rows)
        with self.assertRaises(ValueError):
            distance_bounds([{}],49.)

    def test_missing_or_invalid_metadata(self):
        self.assertEqual(distance_bounds([{}])[1],0)
        self.assertEqual(distance_bounds([{"working_distance_mm":"50"}])[1],0)
        with self.assertRaises(ValueError):
            distance_bounds([{}],float("nan"))

    def test_shift_uses_local_z_not_base_z(self):
        q=Rotation.from_euler("y",90,degrees=True).as_quat()
        original=Target(1.,2.,3.,*q)
        changed=shifted_targets([original],.03)[0]
        np.testing.assert_allclose([changed.x,changed.y,changed.z],[1.03,2,3])
        self.assertEqual(original.x,1.)
        self.assertEqual(changed.qy,original.qy)

    def test_candidate_cap_included_and_no_overshoot(self):
        for cap in [.001,.02,.027,.08]:
            candidates=offset_candidates(cap)
            self.assertEqual(candidates[-1],cap)
            self.assertTrue(all(0<c<=cap for c in candidates))
        self.assertEqual(probe_indices(1),[0])

    def test_bridge_prevents_cumulative_shrinking_and_converts_units(self):
        path=Path(__file__).resolve().parents[1]/"openarmx-painting-robot/core/trajectory_reachability.py"
        spec=importlib.util.spec_from_file_location("bridge",path)
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        cap=module._max_standoff_advance_m
        q=np.array([0.,0.,0.,1.])
        record={"surface_point_product":[0,0,200]}
        self.assertAlmostEqual(cap(record,np.zeros(3),q,.001,200),.08)
        self.assertAlmostEqual(cap(record,np.array([0,0,50]),q,.001,200),.03)
        self.assertAlmostEqual(cap(record,np.array([0,0,80]),q,.001,200),0)
        self.assertEqual(cap({},np.zeros(3),q,.001,200),0)
        self.assertAlmostEqual(cap({"surface_point_product":[0,0,75]},np.zeros(3),q,.001,75),.025)
        self.assertEqual(cap({"surface_point_product":[0,0,50]},np.zeros(3),q,.001,75),0.)

if __name__=="__main__":
    unittest.main()
