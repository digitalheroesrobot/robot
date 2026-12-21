"""Offline tests of conveyor CSV visualization; no ROS or GUI required."""
import csv
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from core.conveyor_preview import FIELDS, load_preview, points_to_world


class ConveyorPreviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/"preview.csv"
        # Robot yaw 180 degrees, product reference .59m, 30mm/s.
        self.wr=np.eye(4)
        self.wr[:3,:3]=Rotation.from_euler("z",180,degrees=True).as_matrix()
        self.wr[:3,3]=[.94,.65,.4]
        self.wp=np.eye(4)
        self.wp[:3,3]=[.59,.0,.8]
        self.payload=dict(status="TIMED_KINEMATIC_PREVIEW",analysis_only=True,failures=[],
            collision_status="MOVING_SCENE_NOT_VALIDATED",robot="robot1",
            entry_world_x_m=.59,reference_world_x_m=.59,conveyor_speed_mm_s=30.,input_count=4,
            frame_context=dict(world_robot=self.wr.tolist(),world_product_reference=self.wp.tolist()),
            groups=[])
        self.rows=[]
        for gid,times,indices in [("1",[11.6666666666667,15.0596333333333],[1,2]),
                                   ("2",[15.1666666666667,16.1318333333333],[3,4])]:
            targets=[]
            for idx,t in zip(indices,times):
                target=dict(x=.295923154712-.03*t,y=.64,z=.58,qx=0.,qy=0.,qz=0.,qw=1.)
                targets.append(target)
                self.rows.append(dict(t=t,group_id=gid,**target))
            self.payload["groups"].append(dict(group_id=gid,times_s=times,
                world_x_m=[.59+.03*t for t in times],row_indices=indices,targets=targets))
        self.write()

    def write(self):
        with self.path.open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=FIELDS)
            writer.writeheader();writer.writerows(self.rows)
        Path(str(self.path)+".analysis.json").write_text(json.dumps(self.payload))

    def test_exact_group_positions_and_clock(self):
        preview=load_preview(self.path)
        first=preview.sample(preview.groups[0].times[0])
        second=preview.sample(preview.groups[1].times[0])
        self.assertAlmostEqual(first.product_x_m,.940)
        self.assertAlmostEqual(second.product_x_m,1.045)
        self.assertEqual(first.waypoint_index,1)
        self.assertEqual(second.waypoint_index,3)
        self.assertAlmostEqual(preview.sample(preview.end_s).product_x_m,1.073955)
        self.assertEqual(preview.sample(0.).phase,"WAITING FOR START")
        self.assertIsNone(preview.sample(15.12).position_robot_m)
        self.assertIn("TRANSFER",preview.sample(15.12).phase)

    def test_world_transform_with_negative_robot_x_and_moving_product(self):
        preview=load_preview(self.path)
        time=preview.groups[0].times[0]
        first=preview.sample(time)
        expected=points_to_world(first.position_robot_m,self.wr)
        self.assertAlmostEqual(expected[0],.94-first.position_robot_m[0])
        moved=preview.product_pose(self.wp,time)
        self.assertAlmostEqual(moved[0,3],.94)
        np.testing.assert_allclose(moved[1:,3],self.wp[1:,3])
        before=points_to_world(np.array([.295923154712,.64,.58]),self.wr)
        self.assertAlmostEqual(expected[0]-before[0],.35)
        self.assertAlmostEqual(expected[1]-before[1],0.)

    def test_interpolate_in_group_only_and_sign_invariant_quaternion(self):
        self.rows[1]["qw"]=-1.
        self.payload["groups"][0]["targets"][1]["qw"]=-1.
        self.write()
        preview=load_preview(self.path)
        sample=preview.sample(float(np.mean(preview.groups[0].times)))
        np.testing.assert_allclose(sample.position_robot_m,np.mean(preview.groups[0].positions,axis=0))
        self.assertAlmostEqual(abs(sample.quaternion_robot[3]),1.)
        self.assertIsNone(sample.waypoint_index)

    def test_reject_static_csv_or_modified_pair(self):
        Path(str(self.path)+".analysis.json").unlink()
        with self.assertRaises(OSError):
            load_preview(self.path)
        self.rows[0]["x"]+=.01
        self.write()
        with self.assertRaisesRegex(ValueError,"differ"):
            load_preview(self.path)

    def test_reject_mismatched_conveyor_position_and_incomplete_job(self):
        self.payload["groups"][0]["world_x_m"][0]+=.05
        self.write()
        with self.assertRaises(ValueError):
            load_preview(self.path)
        self.payload["status"]="INCOMPLETE"
        self.write()
        with self.assertRaises(ValueError):
            load_preview(self.path)

    def test_snapshot_allows_current_x_only_and_legacy_requires_confirmation(self):
        preview=load_preview(self.path)
        current=self.wp.copy();current[0,3]=.94
        _,reference=preview.resolve_frames("robot1",self.wr,current)
        np.testing.assert_allclose(reference,self.wp)
        current[1,3]+=.01
        with self.assertRaisesRegex(ValueError,"Y/Z"):
            preview.resolve_frames("robot1",self.wr,current)
        with self.assertRaisesRegex(ValueError,"belongs"):
            preview.resolve_frames("robot2",self.wr,self.wp)
        robot_changed=self.wr.copy();robot_changed[0,3]+=.01
        with self.assertRaisesRegex(ValueError,"installation"):
            preview.resolve_frames("robot1",robot_changed,self.wp)
        self.payload.pop("frame_context")
        self.write()
        legacy=load_preview(self.path)
        with self.assertRaisesRegex(ValueError,"Older preview"):
            legacy.resolve_frames("robot1",self.wr,self.wp)
        legacy.resolve_frames("robot1",self.wr,self.wp,allow_legacy=True)

    def test_load_real_exporter_output_without_changing_csv_schema(self):
        from core.trajectory_reachability import write_conveyor_preview_csv
        path=Path(self.tmp.name)/"exported.csv"
        write_conveyor_preview_csv(path,self.payload,"robot1")
        with path.open() as stream:
            self.assertEqual(tuple(csv.DictReader(stream).fieldnames),FIELDS)
        preview=load_preview(path)
        self.assertEqual(len(preview.groups),2)
        self.assertAlmostEqual(preview.sample(preview.groups[1].times[0]).product_x_m,1.045)

    def test_export_load_configured_and_zero_speed(self):
        from core.trajectory_reachability import write_conveyor_preview_csv
        from core.conveyor_group_report import ordered_preview_groups
        for speed in (0., 12.5, 45.):
            self.payload["conveyor_speed_mm_s"]=speed
            for group in self.payload["groups"]:
                group["world_x_m"]=[.59+t*speed/1000. for t in group["times_s"]]
                for t,target in zip(group["times_s"],group["targets"]):
                    target["x"]=.295923154712-t*speed/1000.
            groups=ordered_preview_groups(self.payload)
            self.assertEqual(len(groups),2)
            path=Path(self.tmp.name)/"exported.csv"
            write_conveyor_preview_csv(path,self.payload,"robot1")
            preview=load_preview(path)
            self.assertAlmostEqual(preview.speed_m_s,speed/1000.)
            self.assertAlmostEqual(preview.sample(preview.end_s).product_x_m,.59+preview.end_s*speed/1000.)

    def test_invalid_frame_and_time_rejected(self):
        self.payload["frame_context"]["world_robot"][0][0]=2.
        self.write()
        with self.assertRaises(ValueError):
            load_preview(self.path)
        self.payload["frame_context"]["world_robot"]=self.wr.tolist()
        self.write()
        preview=load_preview(self.path)
        for value in (float("nan"),-1,preview.end_s+1):
            with self.assertRaises(ValueError):
                preview.sample(value)

