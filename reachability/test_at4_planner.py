"""Headless moving-conveyor numerical simulation; no ROS or real hardware."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from AT4_Planner import (PlanRejected, Cancelled, prepare, schedule, export_csv,
                         sample_times, transfer, full_pose_ik)
from Painting_Timing import retime_paint


class LinearRobot:
    lower=np.full(7,-3.)
    upper=np.full(7,3.)
    def fk(self,q):
        jac=np.zeros((3,7)); jac[:3,:3]=np.eye(3)
        return np.asarray(q[:3]),np.eye(3),jac,np.zeros((3,7))


def exact_ik(model,p,r,seed):
    q=seed.copy(); q[:3]=p
    return q


class AT4Tests(unittest.TestCase):
    def setUp(self):
        self.model=LinearRobot()
        self.limits=(np.full(7,2.),np.full(7,10.),np.full(7,np.inf))
        self.settings=dict(conveyor=.03,current_x=.59,axis=[1.,0.,0.],
            x_min=.59,x_max=1.2,resolution=.005,paint_speed=.15,nominal_mm=50.,scale=1.)
        self.initial=np.array([0.,0.,.2,0.,0.,0.,0.])

    def group(self,gid,x,y):
        q=np.zeros((21,7)); q[:,0]=np.linspace(0.,.15,21); q[:,1]=y; q[:,2]=.2
        poses=np.c_[q[:,:3],np.tile([0.,0.,0.,1.],(len(q),1))]
        source=[dict(nozzle_point_product=p[:3],quaternion_product_xyzw=p[3:],
                     surface_point_product=p[:3]+[0,0,.05]) for p in poses]
        section=dict(poses=poses,source_rows=list(range(1,len(q)+1)),section=1,internal_bore=False,
            painting_speed_mm_s=150.,segments=[dict(kind="paint",positions=q)])
        return dict(group_id=gid,selected_x_m=x,validated_job=dict(
            source_records=source,approved_tilt_deg=10.,robot_product_transform=np.eye(4),
            plan=dict(world_x_m=x,sections=[section])))

    def inputs(self,x2=.66):
        return prepare([self.group(1,.59,0),self.group(2,x2,.1)],self.model,self.limits,self.settings,lambda:None)

    def run_schedule(self,items,collision=lambda t,q:True):
        return schedule(items,self.model,self.limits,self.initial,self.settings,collision,ik=exact_ik)

    def test_two_groups_motion_and_transfers(self):
        checks=[]
        result=self.run_schedule(self.inputs(),lambda t,q:checks.append((t,q.copy())) or True)
        self.assertEqual([item["group"] for _,_,item in result if item],[1,2])
        for (t,a,_),(u,b,_) in zip(result,result[1:]):
            self.assertAlmostEqual(t+a["duration"],u)
            for derivative in range(3):
                np.testing.assert_allclose(a["spline"](a["duration"],derivative),b["spline"](0.,derivative),atol=1e-8)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"at4.csv"
            export_csv(path,result,self.model,self.settings)
            with path.open() as f: rows=list(csv.DictReader(f))
            t=np.array([float(r["at4_time_s"]) for r in rows])
            self.assertTrue(np.all(np.diff(t)>0))
            np.testing.assert_allclose([float(r["product_world_x_m"]) for r in rows],.59+.03*t,atol=1e-8)
            self.assertEqual({r["spray_on"] for r in rows},{"0","1"})
            self.assertNotIn("x",rows[0]) # rejects legacy Cartesian execution
            self.assertGreater(len(checks),len(rows))
            Path(str(path)+".plan.json").touch()
            with self.assertRaises(ValueError): export_csv(path,result,self.model,self.settings)

    def test_zero_speed_and_different_confirmed_x(self):
        self.settings["conveyor"]=0.
        with self.assertRaisesRegex(PlanRejected,"Zero conveyor"):
            self.run_schedule(self.inputs())
        result=self.run_schedule(self.inputs(x2=.59))
        self.assertEqual(sum(item is not None for _,_,item in result),2)

    def test_collision_rejects_entire_schedule(self):
        with self.assertRaisesRegex(PlanRejected,"No complete"):
            self.run_schedule(self.inputs(),lambda t,q:False)

    def test_missing_rows_and_repeats_rejected(self):
        g=self.group(1,.59,0)
        g["validated_job"]["source_records"][0]["_repeat_count"]=2
        with self.assertRaisesRegex(PlanRejected,"repeated"):
            prepare([g],self.model,self.limits,self.settings,lambda:None)

    def test_cancelled(self):
        def stop(): raise Cancelled("stop")
        with self.assertRaises(Cancelled):
            schedule(self.inputs(),self.model,self.limits,self.initial,self.settings,lambda *_:True,stop=stop)

    def test_joint_bounds_on_transfer(self):
        with self.assertRaises(PlanRejected):
            transfer(self.model,self.limits,np.zeros(7),np.zeros(7),np.zeros(7),
                     np.ones(7)*4,np.zeros(7),np.zeros(7),10.)

    def test_default_full_pose_ik_and_bore_ladder(self):
        q=full_pose_ik(self.model,np.array([.2,.1,.3]),np.eye(3),self.initial)
        np.testing.assert_allclose(q[:3],[.2,.1,.3],atol=1e-5)
        group=self.group(1,.59,0)
        group["validated_job"]["plan"]["sections"][0]["internal_bore"]=True
        for row in group["validated_job"]["source_records"]:
            row["surface_point_source"]="INTERNAL_BORE_SURFACE"
        item=prepare([group],self.model,self.limits,self.settings,lambda:None)[0]
        self.assertEqual([round(speed*1000) for speed,_ in item["variants"]],[150,125,100,75,50])

    def test_surface_hit_and_standoff_rejection(self):
        group=self.group(1,.59,0)
        group["validated_job"]["source_records"][4]["surface_point_product"]-=np.array([0,0,.01])
        with self.assertRaisesRegex(PlanRejected,"surface witness"):
            prepare([group],self.model,self.limits,self.settings,lambda:None)

    def test_unreachable_window(self):
        items=self.inputs()
        self.settings["x_max"]=.60
        with self.assertRaises(PlanRejected): self.run_schedule(items)

if __name__=="__main__": unittest.main()
