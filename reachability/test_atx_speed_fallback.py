"""Window-constrained AT2 fallback: pure mocked scene, no ROS or private replay data."""
import copy
import unittest
import numpy as np
from core.atx_route_draft import group_speed_bounds,retime_group_records
from core.trajectory_x_search import search
from core.confirmed_world_x import FIELD

def rows(window=6.,length=180.,split=False):
    return [dict(group_id=1,stroke_id=i//2 if split else 0,
        nozzle_point_product=np.array([i*length/(3 if not split else 2),0.,0.]),
        quaternion_product_xyzw=np.array([0.,0.,0.,1.]),
        _atx_target_speed_mm_s=150.,_atx_end_x_m=.5+.03*window,
        _atx_window_s=window,_atx_painting_time_s=length/150.,**{FIELD:.5})
        for i in range(4)]

def result(input_rows,low,high,speeds,passed=True):
    n=len(input_rows)
    sections=[];dyn=[]
    for i,speed in enumerate(speeds,1):
        ids=list(range(1,n+1)) if len(speeds)==1 else list(range(2*i-1,2*i+1))
        sections.append(dict(section=i,source_rows=ids,poses=[[0]*7]*len(ids),
                             painting_speed_mm_s=speed,segments=[dict(kind="paint")]))
        dyn.append(dict(section=i,source_rows=ids,status="PREFLIGHT_PASSED",timing={"duration_s":1.}))
    return dict(input_count=n,pass_count=n,fail_count=0,unprocessed_count=0,
        results=[dict(index=i,status="PASS",group_id=1,
                      product_position_source_units=r["nozzle_point_product"],
                      product_quaternion_xyzw=r["quaternion_product_xyzw"])
                 for i,r in enumerate(input_rows)],
        painting_plan_error=None if passed else "Acceleration limit",
        painting_plan=dict(robot="robot1",status="JOINT_GEOMETRY_ONLY",world_x_m=.5,
            at2_speed_range_mm_s=[low,high],sections=sections),
        fixed_x_dynamics=dict(sections=dyn))

class Scene:
    def __init__(self,*args): pass
    def __enter__(self): return self
    def __exit__(self,*args): pass
    def place(self,transform): pass
    def verify(self): pass

class SpeedFallbackTests(unittest.TestCase):
    def test_floor_from_window_and_fixed_x(self):
        r=rows(window=3.)
        bounds=group_speed_bounds(r,30.,300.,start_x=.5,conveyor_mm_s=30.)
        np.testing.assert_allclose(bounds,[60.,150.])
        new=retime_group_records(r,90.,bounds)
        self.assertEqual(new[0]["_atx_target_speed_mm_s"],90.)
        self.assertEqual(new[0]["_atx_painting_time_s"],2.)
        self.assertEqual(new[0]["_atx_end_x_m"],r[0]["_atx_end_x_m"])
        self.assertEqual(r[0]["_atx_target_speed_mm_s"],150.)
        with self.assertRaisesRegex(ValueError,"outside"):
            retime_group_records(r,50.,bounds)
        with self.assertRaisesRegex(ValueError,"conveyor"):
            group_speed_bounds(r,30.,300.,start_x=.5,conveyor_mm_s=31.)
    def test_user_example_explicit_selected_speed_and_start(self):
        start,end,length=.885,1.055,347.1
        window=(end-start)/.03
        speed=length/window
        r=rows(window=window,length=length)
        for row in r:
            row.update({FIELD:start,"_atx_selected_start_x_m":start,
                "_atx_end_x_m":end,"_atx_target_speed_mm_s":speed,"_atx_painting_time_s":window})
        self.assertAlmostEqual(speed,61.25294117647059)
        np.testing.assert_allclose(group_speed_bounds(r,30.,300.,start_x=start,conveyor_mm_s=30.,source_mm_factor=1.),[speed,speed])
        for row in r:
            row["_atx_target_speed_mm_s"]=150.
            row["_atx_painting_time_s"]=length/150.
        with self.assertRaisesRegex(ValueError,"speed changed"):
            group_speed_bounds(r,30.,300.,start_x=start,conveyor_mm_s=30.,source_mm_factor=1.)

    def test_calculated_subminimum_speed_is_fixed_through_at2(self):
        length,window=121.6,5.5
        speed=length/window
        r=rows(window=window,length=length)
        for row in r:
            row.update(_atx_calculated_speed=True,_atx_target_speed_mm_s=speed,
                       _atx_painting_time_s=window,_atx_selected_start_x_m=.5)
        self.assertAlmostEqual(speed,22.10909090909091)
        np.testing.assert_allclose(group_speed_bounds(r,30.,300.,start_x=.5,
            conveyor_mm_s=30.,source_mm_factor=1.),[speed,speed])
        calls=[]
        def analyse(source,*args,**kw):
            low,high=kw["fixed_x_min_paint_speed_mm_s"],kw["fixed_x_paint_speed_mm_s"]
            calls.append((low,high))
            return result(source,low,high,[speed])
        job=self.run_search(r,analyse)["validated_job"]
        self.assertEqual(calls,[(speed,speed)])
        self.assertAlmostEqual(job["plan"]["atx_certified_speed_mm_s"],speed)
        r[0]["_atx_target_speed_mm_s"]=150.
        with self.assertRaises(ValueError):
            group_speed_bounds(r,30.,300.,start_x=.5,conveyor_mm_s=30.,source_mm_factor=1.)

    def test_hole_exact_window_cruise_never_uses_normal_default(self):
        for saved_speed in (150.,60.39):
            length=201.3
            window=(.735-.635)/.03
            r=rows(window=window,length=length)
            for row in r:
                row[FIELD]=.635
                row["_hole_route"]=True
                row["_atx_end_x_m"]=.735
                row["_atx_target_speed_mm_s"]=saved_speed
                row["_atx_painting_time_s"]=length/saved_speed
            bounds=group_speed_bounds(r,30.,300.,start_x=.635,conveyor_mm_s=30.,
                                      source_mm_factor=1.)
            np.testing.assert_allclose(bounds,[60.39,60.39])
            exact=retime_group_records(r,bounds[0],bounds)
            self.assertAlmostEqual(exact[0]["_atx_painting_time_s"],window)
            with self.assertRaisesRegex(ValueError,"outside"):
                retime_group_records(r,150.,bounds)
            r[-1]["nozzle_point_product"][0]+=1.
            with self.assertRaisesRegex(ValueError,"length changed"):
                group_speed_bounds(r,30.,300.,start_x=.635,conveyor_mm_s=30.,source_mm_factor=1.)

    def test_hole_at2_uses_exact_calculated_speed_only(self):
        r=rows(window=3.,length=180.)
        for row in r:row["_hole_route"]=True
        calls=[]
        def analyse(source,*args,**kw):
            low,high=kw["fixed_x_min_paint_speed_mm_s"],kw["fixed_x_paint_speed_mm_s"]
            calls.append((low,high))
            return result(source,low,high,[60.])
        report=self.run_search(r,analyse)
        np.testing.assert_allclose(calls,[(60.,60.)])
        self.assertAlmostEqual(report["validated_job"]["source_records"][0]["_atx_painting_time_s"],3.)
        self.assertEqual(report["validated_job"]["plan"]["atx_certified_speed_mm_s"],60.)

    def test_exact_when_no_slack_or_single_station(self):
        r=rows(window=1.2)
        self.assertEqual(group_speed_bounds(r,30.,300.,start_x=.5,conveyor_mm_s=30.),(150.,150.))
        r=rows()
        for x in r:x["_atx_single_station"]=True
        self.assertEqual(group_speed_bounds(r,30.,300.,start_x=.5,conveyor_mm_s=30.),(150.,150.))
    def run_search(self,r,analyse):
        product=np.eye(4);product[0,3]=.5
        return search(r,np.eye(4),"mm",".",
            robot_product_transform=product,product_world_x_m=.5,world_x_robot_direction=np.array([1,0,0]),
            search_context=dict(vertices_m=np.zeros((3,3)),faces=np.array([[0,1,2]]),world_product=product,
                world_robot=np.eye(4),motion=dict(workspace_conveyor_speed_mm_s=30.)),
            robot_name="robot1",fixed_x_filter=True,fixed_x_min_paint_speed_mm_s=30.,
            fixed_x_paint_speed_mm_s=300.,confirmed_only=True,retain_jobs=True,
            analyse=analyse,scene_factory=Scene)["groups"][0]
    def test_certified_speed_replaces_target_in_both_at4_and_ui_records(self):
        r=rows()
        def analyse(source,*args,**kw):
            lo,hi=kw["fixed_x_min_paint_speed_mm_s"],kw["fixed_x_paint_speed_mm_s"]
            self.assertEqual((lo,hi),(30.,150.))
            return result(source,lo,hi,[78.])
        job=self.run_search(r,analyse)["validated_job"]
        self.assertEqual(job["plan"]["atx_certified_speed_mm_s"],78.)
        for key in ("records","source_records"):
            self.assertTrue(all(x["_atx_target_speed_mm_s"]==78. for x in job[key]))
            self.assertAlmostEqual(job[key][0]["_atx_painting_time_s"],180./78.)
        self.assertEqual(r[0]["_atx_target_speed_mm_s"],150.)
    def test_reject_if_window_too_short_for_certified_speed(self):
        def analyse(source,*args,**kw):
            return result(source,kw["fixed_x_min_paint_speed_mm_s"],kw["fixed_x_paint_speed_mm_s"],[54.])
        report=self.run_search(rows(window=3.),analyse)
        self.assertNotIn("validated_job",report)
        self.assertFalse(report["attempts"][0]["passed"])
    def test_multi_stroke_rechecks_common_cruise(self):
        calls=[]
        def analyse(source,*args,**kw):
            low,high=kw["fixed_x_min_paint_speed_mm_s"],kw["fixed_x_paint_speed_mm_s"]
            calls.append((low,high))
            return result(source,low,high,[90.,78.] if len(calls)==1 else [78.,78.])
        report=self.run_search(rows(split=True),analyse)
        self.assertEqual(calls,[(30.,150.),(78.,78.)])
        self.assertEqual(report["validated_job"]["plan"]["atx_certified_speed_mm_s"],78.)
if __name__=="__main__": unittest.main()
