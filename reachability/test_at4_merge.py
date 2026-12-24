"""Offline tests for merging conveyor-compensated painting-only exports."""
import csv
import io
import json
import tempfile
import unittest
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))

from core.at4_merge import merge_at4_pairs, save_merged_at4
from core.trajectory_4 import AT4_WAYPOINT_COLUMNS


class MergeTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def pair(self,name,groups):
        path=self.root/(name+".csv")
        meta=[]
        with path.open("w",newline="") as f:
            writer=csv.writer(f);writer.writerow(AT4_WAYPOINT_COLUMNS)
            for gid,ts,xs in groups:
                joints=[]
                for i,(t,x) in enumerate(zip(ts,xs)):
                    writer.writerow([t,x,.1+i*.001,.2,.3,0,0,0,1,gid])
                    joints.append([i*.01]*7)
                meta.append(dict(group_id=gid,velocity="0.06",joints=joints,time_s=ts,
                                 world_x_m=xs,validation_scope="PAINT_ONLY_SIMULATION",
                                 execution_preflight_required=True,executable=False))
        Path(str(path)+".joints.json").write_text(json.dumps(meta))
        return path

    def test_robot3_pair_identity_and_joint_order(self):
        a=self.pair("a",[("1",[0,1],[.4,.43])])
        b=self.pair("b",[("1",[0,1],[.5,.53])])
        for path in (a,b):
            side=Path(str(path)+".joints.json")
            groups=json.loads(side.read_text())
            groups[0].update(robot_name="robot3",
                joint_names=[f"openarmx_robot3_left_joint{i}" for i in range(1,8)])
            side.write_text(json.dumps(groups))
        self.assertEqual(json.loads(merge_at4_pairs([a,b],30,robot_name="robot3")["joints"])[0]["robot_name"],"robot3")
        with self.assertRaisesRegex(ValueError,"robot identity"):
            merge_at4_pairs([a,b],30)
        side=Path(str(b)+".joints.json")
        groups=json.loads(side.read_text());groups[0]["joint_names"].reverse()
        side.write_text(json.dumps(groups))
        with self.assertRaisesRegex(ValueError,"joint order"):
            merge_at4_pairs([a,b],30,robot_name="robot3")

    def test_merge_local_times_sorted_by_x_and_no_transfer_rows(self):
        a=self.pair("a",[("1",[0,4.5],[.499,.634])])
        b=self.pair("b",[("1",[0,1],[.700,.730])])
        result=merge_at4_pairs([b,a],30)
        rows=list(csv.DictReader(io.StringIO(result["csv"].decode())))
        groups=json.loads(result["joints"])
        self.assertEqual(len(rows),4)
        self.assertEqual([float(r["t"]) for r in rows],[0,4.5,6.7,7.7])
        self.assertEqual([r["group_id"] for r in rows],["1","1","2","2"])
        self.assertEqual([float(r["world_x_m"]) for r in rows],[.499,.634,.700,.730])
        self.assertEqual(groups[1]["time_s"],[6.7,7.7])
        self.assertEqual(groups[1]["joints"],[[0.]*7,[.01]*7])
        self.assertAlmostEqual(result["gaps"][0]["duration_s"],2.2)
        self.assertTrue(all(not g["executable"] and g["execution_preflight_required"] for g in groups))

    def test_small_x_gap_uses_conveyor_clock(self):
        a=self.pair("a",[("7",[0,4.5],[.499,.634])])
        b=self.pair("b",[("8",[0,1],[.635,.665])])
        result=merge_at4_pairs([a,b],30)
        self.assertAlmostEqual(result["gaps"][0]["duration_s"],1/30)
        groups=json.loads(result["joints"])
        self.assertAlmostEqual(groups[1]["time_s"][0],4.5+1/30)

    def test_internal_group_timing_and_metadata_preserved(self):
        a=self.pair("a",[("12",[3,4],[.4,.43]),("23",[5,6],[.46,.49])])
        b=self.pair("b",[("12",[7,8],[.52,.55])])
        result=merge_at4_pairs([b,a],30)
        groups=json.loads(result["joints"])
        self.assertEqual([g["time_s"] for g in groups],[[0,1],[2,3],[4,5]])
        self.assertEqual([g["group_id"] for g in groups],["1","2","3"])
        self.assertEqual([g["velocity"] for g in groups],["0.06"]*3)
        self.assertEqual(result["samples"],6)

    def test_overlap_touch_and_speed_mismatch_rejected(self):
        a=self.pair("a",[("1",[0,1],[.4,.43])])
        for x in (.42,.43):
            b=self.pair("b",[("1",[0,1],[x,x+.03])])
            with self.assertRaisesRegex(ValueError,"Overlapping or touching"):
                merge_at4_pairs([a,b],30)
        b=self.pair("b",[("1",[0,1],[.5,.54])])
        with self.assertRaisesRegex(ValueError,"conveyor speed/clock"):
            merge_at4_pairs([a,b],30)

    def test_missing_or_mismatched_joint_sidecar_rejected(self):
        a=self.pair("a",[("1",[0,1],[.4,.43])])
        b=self.pair("b",[("1",[0,1],[.5,.53])])
        p=Path(str(b)+".joints.json")
        groups=json.loads(p.read_text());groups[0]["time_s"][1]=2;p.write_text(json.dumps(groups))
        with self.assertRaisesRegex(ValueError,"time or World X mismatch"):
            merge_at4_pairs([a,b],30)
        p.unlink()
        with self.assertRaisesRegex(ValueError,"matching .* missing"):
            merge_at4_pairs([a,b],30)

    def test_export_exclusive_no_plan(self):
        a=self.pair("a",[("1",[0,1],[.4,.43])])
        b=self.pair("b",[("1",[0,1],[.5,.53])])
        result=merge_at4_pairs([a,b],30)
        path=self.root/"complete.csv"
        c,j=save_merged_at4(path,result)
        self.assertEqual(c.read_bytes(),result["csv"])
        self.assertEqual(j.read_bytes(),result["joints"])
        self.assertFalse(Path(str(path)+".plan.json").exists())
        with self.assertRaises(ValueError):
            save_merged_at4(path,result)
        self.assertEqual(c.read_bytes(),result["csv"])


if __name__=="__main__":
    unittest.main()
