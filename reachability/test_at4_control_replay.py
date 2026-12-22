"""Regression: direct AT4 export -> controller replay, no IK or ROS requirement."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"openarmx-control"/"scripts"))
from openarmx_at4_replay import COLUMNS, load_pair, replay


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.csv = Path(self.tmp.name)/"moving.csv"
        self.json = Path(str(self.csv)+".joints.json")
        self.groups = []
        self.rows = []
        for group, times, speed in (("1",[2.,2.1,2.3],"0.170616"),
                                    ("2",[3.,3.2],"0.2")):
            xs = [.41+.03*(t-2) for t in times]
            qs = [[t/10]*7 for t in times]
            self.groups.append(dict(group_id=group, velocity=speed, joints=qs, time_s=times,
                world_x_m=xs, validation_scope="PAINT_ONLY_SIMULATION",
                executable=False, execution_preflight_required=True))
            self.rows.extend([[t,x,0,0,0,0,0,0,1,group] for t,x in zip(times,xs)])
        self.write()

    def write(self):
        self.json.write_text(json.dumps(self.groups))
        with self.csv.open("w",newline="") as f:
            w=csv.writer(f); w.writerow(COLUMNS); w.writerows(self.rows)

    def test_clock_and_joint_reuse(self):
        samples = load_pair(self.csv, 30.)
        events = []
        now = [100.]
        def sleep(dt):
            now[0] += dt
        def emit(t,x,s):
            events.append((t,x,s,now[0]))
            now[0] += .001  # publishing cost cannot accumulate schedule drift
        replay(samples,30.,emit,clock=lambda:now[0],sleep=sleep,gap_period=.1)
        self.assertEqual([e[2] for e in events if e[2] is not None], list(samples))
        for t,x,s,wall in events:
            self.assertAlmostEqual(wall,100+t-2,places=8)
            self.assertAlmostEqual(x,.41+.03*(t-2))
            if s:
                self.assertEqual(s.joints,(t/10,)*7)
        self.assertTrue(any(s is None for _,_,s,_ in events))
        self.assertAlmostEqual(events[-1][3]-events[0][3],1.2)
        self.assertAlmostEqual(samples[0].speed_mm_s,170.616)

    def test_bad_speed(self):
        with self.assertRaisesRegex(ValueError,"conveyor"):
            load_pair(self.csv, 29.)

    def test_wrong_sidecar(self):
        self.groups[0]["joints"].pop()
        self.write()
        with self.assertRaisesRegex(ValueError,"counts"):
            load_pair(self.csv,30.)

    def test_bad_scope(self):
        self.groups[0]["executable"]=True
        self.write()
        with self.assertRaisesRegex(ValueError,"paint-only"):
            load_pair(self.csv,30.)

    def test_wrong_group_or_time(self):
        self.rows[0][0]+=.01
        self.write()
        with self.assertRaisesRegex(ValueError,"timestamp"):
            load_pair(self.csv,30.)

    def test_missing_csv_sample(self):
        self.rows.pop()
        self.write()
        with self.assertRaisesRegex(ValueError,"sample count"):
            load_pair(self.csv,30.)

    def test_stop(self):
        with self.assertRaises(InterruptedError):
            replay(load_pair(self.csv,30.),30.,lambda *_: self.fail("published after stop"),stopped=lambda:True)


if __name__=="__main__":
    unittest.main()
