"""Offline tests of conveyor CSV export integrity; no ROS or GUI required."""
import csv
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from core.conveyor_export_format import FIELDS, load_export


class ConveyorExportFormatTests(unittest.TestCase):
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
        preview=load_export(self.path)
        self.assertAlmostEqual(preview.entry_x_m+preview.speed_m_s*preview.groups[0].times[0],.940)
        self.assertAlmostEqual(preview.entry_x_m+preview.speed_m_s*preview.groups[1].times[0],1.045)
        self.assertEqual(preview.groups[0].row_indices,(1,2))
        self.assertEqual(preview.groups[1].row_indices,(3,4))
        self.assertAlmostEqual(preview.entry_x_m+preview.speed_m_s*preview.end_s,1.073955)
        self.assertLess(preview.groups[0].times[-1],preview.groups[1].times[0])

    def test_reject_static_csv_or_modified_pair(self):
        Path(str(self.path)+".analysis.json").unlink()
        with self.assertRaises(OSError):
            load_export(self.path)
        self.rows[0]["x"]+=.01
        self.write()
        with self.assertRaisesRegex(ValueError,"differ"):
            load_export(self.path)

    def test_reject_mismatched_conveyor_position_and_incomplete_job(self):
        self.payload["groups"][0]["world_x_m"][0]+=.05
        self.write()
        with self.assertRaises(ValueError):
            load_export(self.path)
        self.payload["status"]="INCOMPLETE"
        self.write()
        with self.assertRaises(ValueError):
            load_export(self.path)


    def test_load_real_exporter_output_without_changing_csv_schema(self):
        from core.trajectory_reachability import write_conveyor_preview_csv
        path=Path(self.tmp.name)/"exported.csv"
        write_conveyor_preview_csv(path,self.payload,"robot1")
        with path.open() as stream:
            self.assertEqual(tuple(csv.DictReader(stream).fieldnames),FIELDS)
        preview=load_export(path)
        self.assertEqual(len(preview.groups),2)
        self.assertAlmostEqual(preview.entry_x_m+preview.speed_m_s*preview.groups[1].times[0],1.045)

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
            preview=load_export(path)
            self.assertAlmostEqual(preview.speed_m_s,speed/1000.)
            self.assertAlmostEqual(preview.entry_x_m,.59)
            self.assertAlmostEqual(preview.end_s,self.payload["groups"][-1]["times_s"][-1])

    def test_invalid_frame_and_time_rejected(self):
        self.payload["frame_context"]["world_robot"][0][0]=2.
        self.write()
        with self.assertRaises(ValueError):
            load_export(self.path)
        self.payload["frame_context"]["world_robot"]=self.wr.tolist()
        self.payload["groups"][0]["times_s"][0]=-1.
        self.write()
        with self.assertRaises(ValueError):
            load_export(self.path)
