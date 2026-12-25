"""Selected-area clock and speed regressions independent of robot hardware."""
import unittest
import numpy as np
from core.atx_side_timing import retime_side_slots, joint_timing_weights
from core.recorded_painting_areas import aggregate_area_metrics
from core.confirmed_world_x import FIELD,BATCH
from Adaptive_Paint_Speed import speed_range,search_speed


class SideClockTests(unittest.TestCase):
    def test_seven_strokes_use_full_window_not_max_speed(self):
        start,end,conveyor,gap=.885,1.055,.03,.005
        lengths=[38.2,42.,51.,60.,48.,47.5,63.]
        self.assertAlmostEqual(sum(lengths),349.7)
        parts=[];cursor=start
        for length in lengths:
            finish=cursor+conveyor*length/300.
            parts.append(dict(length_mm=length,start_x_m=cursor,end_x_m=finish,
                checked_bracket_x_m=[start,end],reserved_until_x_m=finish+gap,
                speed_mm_s=300.,painting_time_s=length/300.))
            cursor=finish+gap
        out=retime_side_slots(parts,start,end,conveyor,gap,350.,fixed_first=True)
        area_time=(end-start)/conveyor
        paint_time=area_time-(len(lengths)-1)*gap/conveyor
        speed=sum(lengths)/paint_time
        self.assertAlmostEqual(area_time,5.666666666666667)
        self.assertAlmostEqual(sum(p["painting_time_s"] for p in out),paint_time)
        self.assertAlmostEqual(out[-1]["end_x_m"],end)
        for i,p in enumerate(out):
            self.assertAlmostEqual(p["speed_mm_s"],speed,places=5)
            self.assertAlmostEqual(p["painting_time_s"],p["length_mm"]/p["speed_mm_s"])
            if i:self.assertGreaterEqual(p["start_x_m"]+1e-9,out[i-1]["reserved_until_x_m"])
        rows=[dict(group_id=i,_atx_side_source_group=1,**{FIELD:p["start_x_m"],BATCH:"a"},
                   _atx_side_area_start_x_m=start,_atx_side_area_end_x_m=end) for i,p in enumerate(out)]
        metrics=[dict(group_id=i,draw_order=i,duration_s=p["painting_time_s"],
                   distance_mm=p["length_mm"],repeat_count=1,atx_speed=p["speed_mm_s"]) for i,p in enumerate(out)]
        m=aggregate_area_metrics(rows,metrics,conveyor_mm_s=30.)[0]
        self.assertAlmostEqual(m["area_time_s"],area_time)
        self.assertAlmostEqual(m["duration_s"],paint_time)
        self.assertAlmostEqual(m["paint_average_speed_mm_s"],speed)
        self.assertAlmostEqual(m["spray_off_time_s"],1.)

    def test_joint_aware_clock_reallocates_time_without_losing_strokes(self):
        start,end,v,gap=.96,1.05,.03,.005
        parts=[dict(length_mm=75.,start_x_m=start+i*.03,end_x_m=start+i*.03+.02,
            checked_bracket_x_m=[start,end],reserved_until_x_m=start+i*.03+.02+gap,
            pose_ids=[i*2+1,i*2+2]) for i in range(3)]
        uniform=retime_side_slots(parts,start,end,v,gap,350.,fixed_first=True)
        weighted=retime_side_slots(parts,start,end,v,gap,350.,fixed_first=True,weights=[1.,3.,1.])
        self.assertEqual(len(weighted),len(parts))
        self.assertEqual([p["pose_ids"] for p in weighted],[p["pose_ids"] for p in parts])
        self.assertEqual(weighted[0]["start_x_m"],start)
        self.assertAlmostEqual(weighted[-1]["end_x_m"],end)
        self.assertLess(weighted[1]["speed_mm_s"],uniform[1]["speed_mm_s"])
        self.assertGreater(weighted[0]["speed_mm_s"],uniform[0]["speed_mm_s"])
        for i,p in enumerate(weighted):
            self.assertLessEqual(p["speed_mm_s"],350.+1e-7)
            self.assertAlmostEqual(p["speed_mm_s"]*p["painting_time_s"],75.)
            self.assertAlmostEqual((p["end_x_m"]-p["start_x_m"])/v,p["painting_time_s"])
            if i:self.assertGreaterEqual(p["start_x_m"]+1e-9,weighted[i-1]["end_x_m"]+gap)
        self.assertIsNone(retime_side_slots(parts,start,end,v,gap,50.,weights=[1.,3.,1.]))

    def test_sampled_joint_changes_rank_hard_stroke(self):
        poses=[dict(pose_id=i+1,nozzle_mm=[0,0,i%3*10.]) for i in range(9)]
        stations=[]
        for x in (.96,.965,.97):
            stations.append(dict(x_m=x,solutions=[dict(pose_index=i,
                joints_rad=[(i%3)*(.3 if 3<=i<6 else .02)]+[0.]*6) for i in range(9)]))
        parts=[dict(pose_ids=list(range(i+1,i+4)),checked_bracket_x_m=[.96,.97]) for i in (0,3,6)]
        weights=joint_timing_weights(parts,dict(poses=poses,stations=stations))
        self.assertGreater(weights[1],weights[0])
        self.assertEqual(weights[0],weights[2])
        self.assertEqual(joint_timing_weights(parts,dict(poses=poses,stations=[])),[1.]*3)

    def test_tight_bracket_is_not_extended_for_slow_speed(self):
        p=dict(length_mm=100.,start_x_m=.5,end_x_m=.51,
               checked_bracket_x_m=[.5,.51],reserved_until_x_m=.515)
        out=retime_side_slots([p],.5,.7,.03,.005,350.,fixed_first=True)
        self.assertAlmostEqual(out[0]["speed_mm_s"],300.)
        self.assertAlmostEqual(out[0]["end_x_m"],.51)
        self.assertIsNone(retime_side_slots([p],.5,.7,.03,.005,250.,fixed_first=True))

    def test_new_adaptive_bounds(self):
        self.assertEqual(speed_range(20.,350.),(20.,350.))
        self.assertEqual(search_speed(350.,350.,lambda s:(s,None))[0],350.)
        for lo,hi in [(19,350),(20,351),(350,20)]:
            with self.assertRaises(ValueError):speed_range(lo,hi)


if __name__=="__main__":unittest.main()
