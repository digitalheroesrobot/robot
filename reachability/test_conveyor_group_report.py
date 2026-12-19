"""Moving-group result and existing CSV export ordering regressions."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from core.conveyor_group_report import (build_group_report, route_signature,
    ordered_preview_groups, unsupported_moving_route)
from core.trajectory_reachability import write_conveyor_preview_csv
from core.conveyor_preview import load_preview, FIELDS


def make_pose(i,x):
    return dict(row_index=i,x=x,y=.64,z=.58,qx=0.,qy=0.,qz=0.,qw=1.)


def make_group(gid,indices,xs):
    originals=[make_pose(i,.3) for i in indices]
    targets=[{**orig,"x":orig["x"]-(x-.59)} for orig,x in zip(originals,xs)]
    return dict(group_id=str(gid),world_x_m=xs,times_s=[(x-.59)/.03 for x in xs],
                row_indices=indices,original_targets=originals,targets=targets)


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.records=[dict(group_id=1),dict(group_id=1),dict(group_id=2),dict(group_id=2)]
        self.static=[dict(index=i,group_id=r["group_id"],status="PASS",corrected=(i==0))
                     for i,r in enumerate(self.records)]
        first=make_group(1,[1,2],[.94,1.041789])
        second=make_group(2,[3,4],[1.045,1.073955])
        self.preview=dict(status="TIMED_KINEMATIC_PREVIEW",analysis_only=True,
            collision_status="MOVING_SCENE_NOT_VALIDATED",failures=[],input_count=4,
            entry_world_x_m=.59,reference_world_x_m=.59,conveyor_speed_mm_s=30.,
            groups=[second,first])  # Deliberately shuffled groups, never shuffle rows.
        # Pose quaternion sign alone is not a correction; a real roll is.
        first["targets"][0]["qw"]=-1.
        first["targets"][1]["qz"]=np.sin(.05)
        first["targets"][1]["qw"]=np.cos(.05)
        second["targets"][1]["z"]+=.001

    def test_exact_group_report_and_exclude_conveyor_shift(self):
        rows=build_group_report(self.records,self.static,self.preview,.59,[-1,0,0])
        self.assertEqual([r["group_id"] for r in rows],["1","2"])
        self.assertEqual([r["planned"] for r in rows],[2,2])
        self.assertEqual([r["corrected"] for r in rows],[1,1])
        self.assertEqual(rows[0]["start_x_m"],.94)
        self.assertEqual(rows[0]["end_x_m"],1.041789)
        self.assertEqual(rows[1]["start_x_m"],1.045)
        self.assertEqual(rows[1]["end_x_m"],1.073955)
        self.assertEqual(rows[0]["static_x_m"],.59)
        self.assertEqual(rows[0]["static_corrected"],1)

    def test_unplanned_groups_kept_and_never_exported(self):
        self.preview["status"]="INCOMPLETE"
        self.preview["groups"].pop(0)
        self.preview["failures"]=[["2",3,4,"NO_TIMED_IK"]]
        rows=build_group_report(self.records,self.static,self.preview,.59,[-1,0,0])
        self.assertEqual(rows[1]["planned"],0)
        self.assertEqual(rows[1]["total"],2)
        self.assertIsNone(rows[1]["start_x_m"])
        self.assertEqual(rows[1]["status"],"NO_TIMED_IK")
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"bad.csv"
            with self.assertRaises(ValueError):
                write_conveyor_preview_csv(path,self.preview,"robot1")
            self.assertFalse(path.exists())

    def test_export_sorted_by_x_without_changing_times_or_schema(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"moving.csv"
            write_conveyor_preview_csv(path,self.preview,"robot1")
            with path.open() as stream:
                reader=csv.DictReader(stream)
                self.assertEqual(tuple(reader.fieldnames),FIELDS)
                rows=list(reader)
            self.assertEqual([r["group_id"] for r in rows],["1","1","2","2"])
            self.assertEqual([float(r["t"]) for r in rows],[t for g in reversed(self.preview["groups"]) for t in g["times_s"]])
            self.assertAlmostEqual(float(rows[0]["x"]),-.05)
            audit=json.loads(Path(str(path)+".analysis.json").read_text())
            self.assertEqual([g["group_id"] for g in audit["groups"]],["1","2"])
            self.assertEqual(len(load_preview(path).groups),2)

    def test_dual_export_freezes_each_group_and_uses_static_clock(self):
        robot=np.diag([-1.,-1.,1.,1.])
        product=np.eye(4); product[0,3]=.59
        self.preview["frame_context"]={"world_robot":robot.tolist(),
                                       "world_product_reference":product.tolist()}
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"moving.csv"
            fixed=Path(tmp)/"moving_fixed.csv"
            write_conveyor_preview_csv(path,self.preview,"robot1",fixed_path=fixed)
            with path.open() as stream:
                moving=list(csv.DictReader(stream))
            with fixed.open() as stream:
                reader=csv.DictReader(stream)
                self.assertEqual(tuple(reader.fieldnames),FIELDS)
                stationary=list(reader)
            self.assertEqual([r["group_id"] for r in stationary],["1","1","2","2"])
            self.assertEqual([r["t"] for r in stationary],["0.00","0.01","0.02","0.03"])
            np.testing.assert_allclose([float(r["x"]) for r in stationary],
                                       [-.05,-.05,-.155,-.155],atol=1e-12)
            self.assertAlmostEqual(float(stationary[-1]["z"]),.581)
            self.assertNotEqual(float(moving[1]["x"]),float(stationary[1]["x"]))
            for a,b in zip(moving,stationary):
                for field in ("qx","qy","qz","qw"):
                    self.assertEqual(a[field],b[field])
            self.assertEqual(len(load_preview(path).groups),2)
            audit=json.loads(Path(str(fixed)+".analysis.json").read_text())
            self.assertEqual(audit["status"],"FIXED_GROUP_KINEMATIC_PREVIEW")
            self.assertTrue(audit["analysis_only"])
            self.assertEqual(audit["conveyor_speed_mm_s"],0.)
            self.assertEqual([g["start_world_x_m"] for g in audit["groups"]],[.94,1.045])
            self.assertEqual([g["end_world_x_m"] for g in audit["groups"]],[.94,1.045])
            with self.assertRaises(ValueError):
                load_preview(fixed)  # Moving viewer must not misinterpret fixed CSV.

    def test_fixed_export_resolves_world_x_into_robot_y(self):
        from scipy.spatial.transform import Rotation
        robot=np.eye(4); robot[:3,:3]=Rotation.from_euler("z",90,degrees=True).as_matrix()
        product=np.eye(4); product[0,3]=.59
        self.preview["frame_context"]={"world_robot":robot.tolist(),
                                       "world_product_reference":product.tolist()}
        # Retarget the fixture to this robot's -Y conveyor direction.
        for g in self.preview["groups"]:
            for x,target in zip(g["world_x_m"],g["targets"]):
                target["x"]=.3
                target["y"]=.64-(x-.59)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"moving.csv"; fixed=Path(tmp)/"fixed.csv"
            write_conveyor_preview_csv(path,self.preview,"robot1",fixed_path=fixed)
            with fixed.open() as stream:
                rows=list(csv.DictReader(stream))
            np.testing.assert_allclose([float(r["x"]) for r in rows],[.3]*4,atol=1e-12)
            np.testing.assert_allclose([float(r["y"]) for r in rows],[.29,.29,.185,.185],atol=1e-12)

    def test_invalid_fixed_context_never_writes_partial_pair(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"moving.csv"; fixed=Path(tmp)/"fixed.csv"
            with self.assertRaises(ValueError):
                write_conveyor_preview_csv(path,self.preview,"robot1",fixed_path=fixed)
            self.assertEqual(list(Path(tmp).iterdir()),[])
            self.preview["frame_context"]={"world_robot":np.eye(4).tolist(),
                                          "world_product_reference":np.eye(4).tolist()}
            with self.assertRaises(ValueError):
                write_conveyor_preview_csv(path,self.preview,"robot1",fixed_path=fixed)
            self.assertEqual(list(Path(tmp).iterdir()),[])

    def test_reject_overlapping_group_windows(self):
        self.preview["groups"][0]["world_x_m"][0]=1.04
        self.preview["groups"][0]["times_s"][0]=(1.04-.59)/.03
        with self.assertRaises(ValueError):
            ordered_preview_groups(self.preview)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"overlap.csv"
            with self.assertRaises(ValueError):
                write_conveyor_preview_csv(path,self.preview,"robot1")
            self.assertFalse(path.exists())

    def test_route_signature_changes_on_geometry_group_or_repeat(self):
        rec=dict(group_id=1,nozzle_point_product=[1,2,3],
                 quaternion_product_xyzw=[0,0,0,1],surface_point_product=[1,2,4])
        before=route_signature([rec])
        self.assertEqual(before,route_signature([dict(rec)]))
        self.assertNotEqual(before,route_signature([{**rec,"group_id":2}]))
        self.assertNotEqual(before,route_signature([{**rec,"nozzle_point_product":[1,2,4]}]))
        self.assertNotEqual(before,route_signature([{**rec,"_repeat_count":2}]))
        self.assertNotEqual(before,route_signature([{**rec,"_hole_route":True}]))
        self.assertIsNone(unsupported_moving_route([rec]))
        self.assertIsNotNone(unsupported_moving_route([{**rec,"_repeat_count":2}]))
        self.assertIsNotNone(unsupported_moving_route([{**rec,"spray_on":False}]))
