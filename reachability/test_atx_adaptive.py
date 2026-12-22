"""Synthetic moving conveyor simulation using original AT4 validators."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from ATX_Adaptive_Planner import (schedule,speed_candidates,stroke_orders,PlanRejected,
    reference_path,certified_reference,reference_stations)
from Painting_Timing import retime_paint,validate_bounds
from Compute_Backend import ComputeBackend
from core.atx_adaptive_speed import prepare_geometry


class LinearRobot:
    lower=np.full(7,-3.)
    upper=np.full(7,3.)
    def fk(self,q):
        jac=np.zeros((3,7));jac[:3,:3]=np.eye(3)
        return np.asarray(q[:3]),np.eye(3),jac,np.zeros((3,7))
    def solve(self,p,r,seed):return (np.r_[p,seed[3:]],0.,0.,0.)
    def seeds(self,q,n):yield q


def exact_ik(model,p,r,seed):return np.r_[p,seed[3:]]


def request(circle=False):
    # 150 mm line with 95 mm of conveyor travel. Reference pose and all
    # surface witnesses are independently reachable in this linear test.
    pts=[dict(nozzle_mm=[0.,float(y),200.],surface_mm=[0.,float(y),250.],
              quat_xyzw=[0.,0.,0.,1.],face=0) for y in np.linspace(0,150,31)]
    if circle:
        radius=511.8/(2*np.pi)
        pts=[dict(nozzle_mm=[float(radius*np.cos(a)),float(radius*np.sin(a)),200.],
            surface_mm=[float(radius*np.cos(a)),float(radius*np.sin(a)),250.],
            quat_xyzw=[0.,0.,0.,1.],face=0) for a in np.linspace(0,2*np.pi,105)]
    length=float(np.linalg.norm(np.diff([p["nozzle_mm"] for p in pts],axis=0),axis=1).sum())
    sparse=[dict(pose_id=i+1,surface_id=7,group_id=1,nozzle_mm=p["nozzle_mm"]) for i,p in enumerate(pts[::5])]
    stations=[]
    for x in (.405,.45,.5):
        solutions=[dict(pose_index=i,joints_rad=[x+p["nozzle_mm"][0]/1000.,p["nozzle_mm"][1]/1000.,.2,0.,0.,0.,0.]) for i,p in enumerate(sparse)]
        stations.append(dict(x_m=x,solutions=solutions))
    base=np.eye(4);base[0,3]=.405
    return dict(base=base.tolist(),catalogue=dict(poses=sparse,stations=stations),
        settings=dict(conveyor=.03,current_x=.405,axis=[1.,0.,0.],x_min=.30,x_max=.6,
            min_speed=.05,max_speed=.3,nominal_mm=50.,tilt_deg=10.),
        groups=[dict(group=1,pose_count=len(sparse),windows=[[.405,.5]],
                    strokes=[dict(id=1,group=1,surface=7,length_mm=length,points=pts,internal=False)])])


class AdaptiveTests(unittest.TestCase):
    def test_user_example_and_closed_loop_order(self):
        speeds=speed_candidates(.5118,.095/.03,.05,.3)
        self.assertAlmostEqual(.5118/(.095/.03),.16162105263)
        self.assertTrue(all(.16162105263<s<=.3 for s in speeds))
        self.assertEqual(speed_candidates(1.,1.,.05,.3),[])
        points=[dict(nozzle_mm=p) for p in ([0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,0])]
        for order in stroke_orders(points):
            self.assertEqual(order[0],order[-1])
            self.assertEqual(set(order[:-1]),set(range(4)))

    def test_complete_motion_inside_window_and_c2_transfers(self):
        model=LinearRobot();limits=(np.full(7,2.),np.full(7,10.),np.full(7,np.inf))
        checked=[]
        phases,settings=schedule(request(),model,limits,np.array([.375,0.,.2,0.,0.,0.,0.]),
            lambda x,q:checked.append(x) or True,backend=ComputeBackend("cpu",log=lambda _:None),
            log=lambda _:None,ik=exact_ik,budget_s=30.)
        paint=[(t,p,item) for t,p,item in phases if item]
        self.assertEqual(len(paint),1)
        t,p,item=paint[0];start=settings["current_x"]+.03*t;end=start+.03*p["duration"]
        self.assertGreaterEqual(start,.405-1e-9);self.assertLessEqual(end,.5+1e-9)
        self.assertGreaterEqual(item["speed"],.05);self.assertLessEqual(item["speed"],.3)
        self.assertGreater(len(checked),100)
        for (t,p,_),(u,q,_) in zip(phases,phases[1:]):
            self.assertAlmostEqual(t+p["duration"],u)
            for d in range(3):
                np.testing.assert_allclose(p["spline"](p["duration"],d),q["spline"](0,d),atol=1e-7)

    def test_circle_511mm_and_95mm_window(self):
        r=request(circle=True)
        model=LinearRobot(); limits=(np.full(7,2.),np.full(7,10.),np.full(7,np.inf))
        checked=[]
        phases,settings=schedule(r,model,limits,np.array([.375+.5118/(2*np.pi),0.,.2,0.,0.,0.,0.]),
            lambda x,q:checked.append(x) or True,backend=ComputeBackend("cpu",log=lambda _:None),
            log=lambda _:None,ik=exact_ik,budget_s=30.)
        t,p,item=next((t,p,item) for t,p,item in phases if item)
        start=settings["current_x"]+.03*t
        self.assertGreaterEqual(start,.405-1e-9)
        self.assertLessEqual(start+.03*p["duration"],.5+1e-9)
        self.assertGreater(item["speed"],.161)
        self.assertGreater(len(checked),300)

    def test_dynamics_recovery_preserves_requested_speed_and_original_surface(self):
        model=LinearRobot();limits=(np.full(7,2.),np.full(7,10.),np.full(7,np.inf))
        r=request()
        stroke=r["groups"][0]["strokes"][0]
        backend=ComputeBackend("cpu",log=lambda _:None)
        q,poses,check=reference_path(stroke,list(range(len(stroke["points"]))),.45,r,model,backend,lambda:None)
        # Redundant joint oscillation: every TCP is independently perfect,
        # but the original acceleration is impossible at the requested speed.
        q[:,4]=.015*(-1.)**np.arange(len(q))
        with self.assertRaisesRegex(PlanRejected,"Acceleration"):
            retime_paint(q,model,*limits[:2],paint_speed=.15,jerk=limits[2],fixed_adaptive_speed=True)
        messages=[]
        ref,selected,_=certified_reference(q,poses,check,model,limits,.15,.3,lambda:None,messages.append)
        self.assertEqual(ref["cruise_speed"],.15)
        np.testing.assert_allclose(selected[:,:3],poses[:,:3],atol=1e-5)
        validate_bounds(ref["spline"],model.lower,model.upper,*limits,subdivide_derivatives=True)
        self.assertTrue(any("smoothing joint path" in m for m in messages))
        def jittered(stroke,order,x,r,model,backend,stop):
            q,poses,check=reference_path(stroke,order,x,r,model,backend,stop)
            q[:,4]=.015*(-1.)**np.arange(len(q))
            return q,poses,check
        r["settings"]["min_speed"]=.15
        phases,chosen=schedule(r,model,limits,np.array([.375,0.,.2,0.,0.,0.,0.]),
            lambda *_:True,backend=backend,ik=exact_ik,reference_builder=jittered,
            log=lambda _:None,budget_s=30.)
        t,paint,item=next((t,p,item) for t,p,item in phases if item)
        self.assertEqual(paint["cruise_speed"],item["speed"])
        self.assertLessEqual(chosen["current_x"]+.03*(t+paint["duration"]),.5+1e-9)
        validate_bounds(paint["spline"],model.lower,model.upper,*limits,subdivide_derivatives=True)

    def test_reference_failure_cached_and_other_stations_tried(self):
        model=LinearRobot();limits=(np.full(7,2.),np.full(7,10.),np.full(7,np.inf))
        calls=[]
        def reject(stroke,order,x,*args):
            calls.append((tuple(order),x))
            raise PlanRejected("synthetic reference failure")
        self.assertEqual(reference_stations([.405,.45,.5],.405,.5),[.45,.405,.5])
        with self.assertRaises(PlanRejected):
            schedule(request(),model,limits,np.zeros(7),lambda *_:True,
                backend=ComputeBackend("cpu",log=lambda _:None),reference_builder=reject,
                log=lambda _:None,budget_s=10.)
        self.assertEqual(len(calls),len(set(calls)))
        self.assertEqual({x for _,x in calls},{.405,.45,.5})

    def test_collision_never_exports_partial_schedule(self):
        with self.assertRaises(PlanRejected):
            schedule(request(),LinearRobot(),(np.full(7,2.),np.full(7,10.),np.full(7,np.inf)),
                np.array([.375,0.,.2,0.,0.,0.,0.]),lambda *_:False,
                backend=ComputeBackend("cpu",log=lambda _:None),log=lambda _:None,
                ik=exact_ik,budget_s=10.,max_attempts=2)

    def test_too_short_window_no_export(self):
        r=request();r["groups"][0]["windows"]=[[.405,.406]]
        with self.assertRaises(PlanRejected):
            schedule(r,LinearRobot(),(np.full(7,2.),np.full(7,10.),np.full(7,np.inf)),np.zeros(7),
                lambda *_:True,backend=ComputeBackend("cpu",log=lambda _:None),log=lambda _:None,
                ik=exact_ik,budget_s=1.)

if __name__=="__main__":unittest.main()
