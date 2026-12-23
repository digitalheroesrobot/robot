"""Selected-area clock and speed regressions independent of robot hardware."""
import unittest
import numpy as np
from core.atx_side_timing import retime_side_slots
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
