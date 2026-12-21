"""Offline conveyor planning simulation; no ROS, motion, or real collision scene."""
import unittest
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from Automatic_Conveyor import (source_groups,split_group,plan,schedule,STATUS,search_windows)
from Compute_Backend import ComputeBackend,axial_gpu_seed_batch
from benchmark_compute_backend import fixture
from test_compute_backend import backend as emulated_backend

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"openarmx-painting-robot"))


class LinearFixture:
    """Synthetic seven-joint reach model; only for deterministic scheduler tests."""
    lower=np.full(7,-3.)
    upper=np.full(7,3.)
    center=np.zeros(7)
    chain=[(np.zeros(3),np.eye(3),0,np.array([0,0,1.])),(np.array([2.,0,0]),np.eye(3),None,None)]
    def fk(self,q):
        return np.asarray(q[:3]),np.eye(3),np.c_[np.eye(3),np.zeros((3,4))],np.zeros((3,7))
    def seeds(self,q,count):
        yield np.asarray(q)
    def solve(self,p,r,q):
        return np.r_[p,np.zeros(4)],0.,0.,0.
    def checked_samples(self,targets,path,stop=lambda:None):
        stop()
        return [(i,0.,q[0]) for i,q in enumerate(path)]


def stroke(xyz,patch=1,pattern="contour"):
    return dict(patch_id=patch,pattern=pattern,points=[
        dict(nozzle=np.asarray(p,float),surface=np.asarray(p,float)-[0,0,50.],
             normal=np.array([0,0,-1.]),quat=[0,0,0,1],face=0) for p in xyz])


def linear_stroke(patch=1,offset=0,pattern="contour"):
    return stroke([[offset,x,0] for x in range(0,41,10)],patch,pattern)


def candidate(start,end,start_q=None,end_q=None,margin=.2):
    q=np.zeros(7)
    return dict(start_x=start,end_x=end,start_q=q if start_q is None else np.asarray(start_q),
                end_q=q if end_q is None else np.asarray(end_q),margin=margin)


def config():
    return dict(conveyor_speed_mm_s=30.,painting_speed_mm_s=150.,spacing_mm=5.,
                x_min_m=0.,x_max_m=.7,resolution_mm=5.,budget_s=5.)


class AutoConveyorTests(unittest.TestCase):
    def setUp(self):
        self.cpu=ComputeBackend("cpu",log=lambda _:None)
        self.model=LinearFixture()
        self.product=np.eye(4); self.product[:3,3]=[.35,.1,.2]
        self.robot=np.eye(4)
        self.velocity=np.full(7,4.)
        self.acceleration=np.full(7,20.)
        self.seed=np.zeros(7)

    def run_plan(self,strokes,**kwargs):
        return plan(self.model,strokes,self.product,self.robot,self.seed,self.velocity,
                    self.acceleration,backend=self.cpu,**(config()|kwargs))

    def test_moving_group_schedule_and_source_accounting(self):
        result=self.run_plan([linear_stroke(20),linear_stroke(30,10)])
        self.assertTrue(result["complete_numerical_schedule"],result)
        self.assertEqual(result["status"],STATUS)
        self.assertTrue(result["analysis_only"])
        self.assertIn("NOT_VALIDATED",result["collision_status"])
        self.assertEqual(result["source_waypoints"],10)
        self.assertEqual(result["scheduled_source_waypoints"],10)
        self.assertEqual(result["source_edges"],8)
        self.assertEqual(result["planned_edges"],8)
        prev=0.
        for g in result["groups"]:
            self.assertGreaterEqual(g["start_x"]+1e-9,prev+.03*g["transfer_lower_bound_s"])
            self.assertAlmostEqual(g["end_x"]-g["start_x"],.03*g["duration_s"])
            self.assertAlmostEqual(g["duration_s"],.04/.15)
            self.assertNotIn("joints",g)
            prev=g["end_x"]
        self.assertLessEqual(prev,.7)

    def test_zero_speed_at_configured_pose_and_sequential_clock(self):
        result=self.run_plan([linear_stroke(20),linear_stroke(30,10)],conveyor_speed_mm_s=0.)
        self.assertTrue(result["complete_numerical_schedule"],result)
        self.assertEqual(result["entry_x_m"],.35)
        previous=0.
        for group in result["groups"]:
            self.assertEqual(group["start_x"],.35)
            self.assertEqual(group["end_x"],.35)
            self.assertGreaterEqual(group["start_s"]+1e-9,previous+group["transfer_lower_bound_s"])
            self.assertAlmostEqual(group["end_s"]-group["start_s"],group["duration_s"])
            previous=group["end_s"]
        result=self.run_plan([linear_stroke()],conveyor_speed_mm_s=0.,x_min_m=.4)
        self.assertFalse(result["complete_numerical_schedule"])

    def test_manual_groups_area_and_contiguous_schedule(self):
        import base64,zlib
        def packed(a):
            return base64.b64encode(zlib.compress(a.tobytes())).decode("ascii")
        strokes=[linear_stroke(20),linear_stroke(30,10),linear_stroke(20,20),linear_stroke(40,30)]
        # Two overlapping strokes on group 1, one on group 2, one on group 3.
        evidence=dict(weights=packed(np.array([2.,3.,7.,11.,13.],dtype="<f8")),
            patches=packed(np.array([20,20,30,40,40],dtype="<i8")),
            hits=[packed(np.packbits(np.array(h,dtype=bool))) for h in
                ([1,1,0,0,0],[0,0,1,0,0],[0,1,0,0,0],[0,0,0,1,1])])
        result=self.run_plan(strokes,painting_groups={"20":1,"30":2,"40":3},coverage_evidence=evidence)
        self.assertTrue(result["complete_numerical_schedule"],result)
        self.assertEqual(result["scheduled_source_waypoints"],20)
        self.assertEqual(len(result["painting_group_summaries"]),3)
        self.assertEqual(len(result["groups"]),4)
        ids=[g["painting_group_id"] for g in result["groups"]]
        self.assertEqual(max(i for i,g in enumerate(ids) if g==1)-min(i for i,g in enumerate(ids) if g==1),1)
        last=0.
        for g in result["groups"]:
            self.assertGreaterEqual(g["start_s"]+1e-9,last+g["transfer_lower_bound_s"])
            self.assertAlmostEqual(g["end_x"]-g["start_x"],.03*g["duration_s"])
            self.assertEqual(g["speed_mm_s"],150.)
            last=g["end_s"]
        for summary in result["painting_group_summaries"]:
            self.assertAlmostEqual(summary["geometric_coverage_percent"],100.)
        self.assertEqual(next(g for g in result["painting_group_summaries"] if g["group_id"]==1)["geometric_covered_area_mm2"],5.)

    def test_manual_groups_stationary_and_missing_surface(self):
        result=self.run_plan([linear_stroke(20),linear_stroke(30,10),linear_stroke(20,20)],
            conveyor_speed_mm_s=0.,painting_groups={20:1,30:2,40:3})
        self.assertEqual(result["scheduled_source_waypoints"],15)
        self.assertFalse(result["complete_numerical_schedule"])
        for g in result["groups"]:
            self.assertAlmostEqual(g["start_x"],.35)
            self.assertAlmostEqual(g["end_x"],.35)
        self.assertEqual(next(g for g in result["painting_group_summaries"] if g["group_id"]==3)["missing_geometry_surfaces"],[40])
        with self.assertRaises(ValueError):
            self.run_plan([linear_stroke(20)],painting_groups={30:1})

    def test_manual_groups_partial_failure_reports_source_strokes(self):
        def solver(model,targets,rel,seed,velocity,acceleration,stop,deadline,**kw):
            if targets[0].y>.15: return None,"NO_NUMERICAL_CANDIDATE"
            from Painting_Workspace import workspace_candidate
            return workspace_candidate(model,targets,rel,seed,velocity,acceleration,stop,deadline,**kw)
        good=linear_stroke(20)
        bad=stroke([[0,100,0],[0,110,0],[0,120,0]],30)
        result=self.run_plan([good,bad],painting_groups={20:1,30:1},solver=solver,budget_s=.5)
        self.assertFalse(result["complete_numerical_schedule"])
        self.assertEqual(result["scheduled_source_waypoints"],5)
        self.assertEqual(result["unresolved"][0]["patch_id"],30)

    def test_manual_groups_internal_only_adaptive_speed(self):
        seen=[]
        def fake(model,g,seed,velocity,acceleration,**kw):
            speed=kw["painting_speed"]
            seen.append((g["pattern"],speed))
            if speed>.1: return [],"NO_NUMERICAL_CANDIDATE_FOUND"
            x=kw["launch_x"]
            duration=.04/speed
            c=candidate(x,x+kw["speed"]*duration)
            return [dict(c,duration_s=duration,speed_mm_s=speed*1000.,
                velocity_limit_ratio=.1,acceleration_limit_ratio=.1)],"NUMERICAL_CANDIDATES"
        with patch("Automatic_Conveyor.search_windows",side_effect=fake):
            result=self.run_plan([linear_stroke(20,pattern="internal_circular"),linear_stroke(30)],
                painting_groups={20:1,30:2},conveyor_speed_mm_s=0.)
        self.assertEqual([s for p,s in seen if p.startswith("internal_")],[.15,.125,.1])
        self.assertEqual([s for p,s in seen if p=="contour"],[.15])
        self.assertEqual(result["groups"][0]["speed_mm_s"],100.)

    def test_rotated_robot_preserves_world_x_direction(self):
        self.robot[:3,:3]=Rotation.from_euler("z",180,degrees=True).as_matrix()
        groups,ref,direction=source_groups([linear_stroke()],self.product,self.robot)
        self.assertAlmostEqual(ref,.35)
        np.testing.assert_allclose(direction,[-1,0,0],atol=1e-12)
        first=groups[0]["targets"][0]
        np.testing.assert_allclose([first.x,first.y,first.z],[-.35,-.1,.2],atol=1e-12)

    def test_no_window_never_passes(self):
        result=self.run_plan([linear_stroke()],x_min_m=3.,x_max_m=4.)
        self.assertFalse(result["complete_numerical_schedule"])
        self.assertEqual(result["planned_edges"],0)
        self.assertEqual(result["source_edges"],4)
        self.assertTrue(result["unresolved"])

    def test_split_does_not_remove_source_edges(self):
        groups,_,_=source_groups([linear_stroke()],self.product,self.robot)
        a,b=split_group(groups[0])
        self.assertEqual(a["targets"][-1],b["targets"][0])
        self.assertEqual(len(a["targets"])+len(b["targets"])-1,5)
        for p in ["internal_circular","internal_helical","planar_circle","cylindrical_circle"]:
            protected=source_groups([linear_stroke(pattern=p)],self.product,self.robot)[0][0]
            self.assertEqual(split_group(protected),[])

    def test_global_scheduler_avoids_greedy_late_window(self):
        groups=[
            dict(first=0,last=8,patch_id=1,candidates=[candidate(.4,.5),candidate(.8,.9)]),
            dict(first=0,last=8,patch_id=2,candidates=[candidate(.1,.2),candidate(.45,.55)]),
        ]
        sequence,done=schedule(groups,seed=self.seed,velocity=self.velocity,speed=.03,entry_x=0.)
        self.assertEqual(done,{0,1})
        self.assertEqual([i for i,_,_ in sequence],[1,0])
        self.assertAlmostEqual(sequence[-1][1]["end_x"],.5)

    def test_transfer_lower_bound_blocks_infeasible_schedule(self):
        q=np.ones(7)
        groups=[dict(first=0,last=5,patch_id=1,candidates=[candidate(.01,.02)]),
                dict(first=0,last=5,patch_id=2,candidates=[candidate(.021,.03,q,q)])]
        _,done=schedule(groups,seed=self.seed,velocity=np.ones(7),speed=.03,entry_x=0.)
        self.assertEqual(len(done),1)

    def test_bore_configured_speed_first_then_fallback(self):
        # Isolate speed-choice policy from IK. Never accept a lower speed
        # after a complete configured-speed candidate was found.
        seen=[]
        def fake(*args,**kw):
            seen.append(kw["painting_speed"])
            if kw["painting_speed"]>.1+1e-9: return [],"NO_NUMERICAL_CANDIDATE_FOUND"
            c=candidate(.3,.4)
            return [dict(c,duration_s=.1/.03,speed_mm_s=kw["painting_speed"]*1000,
                         velocity_limit_ratio=.1,acceleration_limit_ratio=.1)],"NUMERICAL_CANDIDATES"
        with patch("Automatic_Conveyor.search_windows",side_effect=fake):
            result=self.run_plan([linear_stroke(pattern="internal_circular")])
        self.assertEqual(seen,[.15,.125,.1])
        self.assertAlmostEqual(result["groups"][0]["speed_mm_s"],100.)
        seen.clear()
        with patch("Automatic_Conveyor.search_windows",side_effect=fake):
            result=self.run_plan([linear_stroke(pattern="contour")])
        self.assertTrue(all(s==.15 for s in seen))
        self.assertFalse(result["complete_numerical_schedule"])

    def test_cancellation_propagates(self):
        def stop(): raise InterruptedError("cancel")
        with self.assertRaises(InterruptedError):
            self.run_plan([linear_stroke()],stop=stop)

    def test_invalid_initial_state_rejected(self):
        self.seed[0]=4.
        with self.assertRaises(ValueError):
            self.run_plan([linear_stroke()])

    def test_independent_gpu_batch_proposes_cpu_refinable_seeds(self):
        model,rng=fixture()
        q=rng.uniform(-.5,.5,(5,7))
        poses=[model.fk(x) for x in q]
        b=emulated_backend()
        initial=q+.02
        proposals=axial_gpu_seed_batch(model,np.array([p[0] for p in poses]),
                   np.array([p[1] for p in poses]),initial,b)
        self.assertEqual(len(proposals),len(q))
        self.assertGreater(b.gpu_calls,0)
        for proposal,pose in zip(proposals,poses):
            self.assertIsNotNone(model.solve(pose[0],pose[1],proposal))
        self.assertEqual(axial_gpu_seed_batch(model,np.array([p[0] for p in poses]),
                    np.array([p[1] for p in poses]),initial,self.cpu),[])

    def test_real_seven_joint_numerical_model(self):
        model,_=fixture()
        q=np.array([.1,-.4,.2,.5,-.1,.4,.15])
        p,r,_,_=model.fk(q)
        source=stroke([(p+np.array([0,i*.001,0]))*1000 for i in range(5)])
        for point in source["points"]:
            point["quat"]=Rotation.from_matrix(r).as_quat()
        result=plan(model,[source],np.eye(4),np.eye(4),q,np.full(7,10.),np.full(7,100.),
                    backend=self.cpu,**(config()|dict(x_max_m=.02,spacing_mm=1.,budget_s=4.)))
        self.assertTrue(result["complete_numerical_schedule"],result)
        self.assertEqual(result["scheduled_source_waypoints"],5)

    def test_geometry_worker_moving_preview_does_not_prune_at_static_x(self):
        import tempfile
        import threading
        import json
        try:
            import vtkmodules
        except ImportError:
            self.skipTest("VTK unavailable")
        from test_standard_waypoints import V,F,PROFILE
        from core.standard_waypoints import generate_and_screen
        with tempfile.TemporaryDirectory() as tmp:
            child=Path(tmp)/"Standard_Workspace.py"
            child.write_text(
                "import sys,json\n"
                "r=json.load(open(sys.argv[1]))\n"
                "assert set(r['world_robots'])=={'robot1'}\n"
                "assert r['automatic_conveyor']['conveyor_speed_mm_s']==30.\n"
                "s=r['strokes'][0]\n"
                "g=dict(stroke_index=0,first=0,last=len(s['points'])-1)\n"
                "p=dict(robot='robot1',status='MOVING_NUMERICAL_PREVIEW_ONLY',analysis_only=True,groups=[g],unresolved=[],complete_numerical_schedule=False)\n"
                "json.dump(p,open(sys.argv[2],'w'))\n")
            def command(_self,args): return [sys.executable,*args[1:]]
            with patch("core.robot1_reachability_runtime.Robot1ReachabilityRuntime.sourced_command",command):
                result=generate_and_screen(V,F,[1,1],[1,1],[1],PROFILE,20.,
                    np.eye(4),{"robot1":np.eye(4),"robot2":np.eye(4)},tmp,threading.Event(),
                    automatic_conveyor=config())
        self.assertIsNone(result["screen"])
        self.assertNotIn("geometry_filter",result)
        self.assertTrue(result["automatic_conveyor"]["analysis_only"])
        self.assertGreater(len(result["strokes"]),0)
        self.assertIn("geometric_candidate_coverage_percent",result["automatic_conveyor"])
        self.assertLessEqual(result["automatic_conveyor"]["geometric_candidate_coverage_percent"],
                             result["coverage"]["after_percent"]+1e-8)

    def test_manual_group_geometry_to_schedule_and_recheck(self):
        import tempfile,threading
        try:
            import vtkmodules
        except ImportError:
            self.skipTest("VTK unavailable")
        from test_standard_waypoints import V,F,PROFILE
        from core.standard_waypoints import generate_and_screen
        with tempfile.TemporaryDirectory() as tmp:
            child=Path(tmp)/"Standard_Workspace.py"
            child.write_text(
                "import sys,json,numpy as np\n"
                f"sys.path.insert(0,{str(ROOT/'reachability')!r})\n"
                "from test_automatic_conveyor import LinearFixture\n"
                "from Automatic_Conveyor import plan\n"
                "from Compute_Backend import ComputeBackend\n"
                "r=json.load(open(sys.argv[1])); opts=r['automatic_conveyor']\n"
                "assert opts['painting_groups']=={'1':1}\n"
                "assert len(opts['coverage_evidence']['hits'])==len(r['strokes'])\n"
                "p=plan(LinearFixture(),r['strokes'],r['world_product'],r['world_robots']['robot1'],np.zeros(7),"
                "np.full(7,4.),np.full(7,20.),backend=ComputeBackend('cpu'),**opts)\n"
                "json.dump(p,open(sys.argv[2],'w'),allow_nan=False)\n")
            def command(_self,args): return [sys.executable,*args[1:]]
            with patch("core.robot1_reachability_runtime.Robot1ReachabilityRuntime.sourced_command",command):
                result=generate_and_screen(V,F,[1,1],[1,1],[1],PROFILE,5.,
                    np.eye(4),{"robot1":np.eye(4)},tmp,threading.Event(),
                    automatic_conveyor=config()|dict(painting_groups={1:1},conveyor_speed_mm_s=0.))
        p=result["automatic_conveyor"]
        self.assertIsNotNone(p,result.get("screen_error"))
        self.assertTrue(p["complete_numerical_schedule"],p)
        self.assertEqual(p["scheduled_source_waypoints"],p["source_waypoints"])
        self.assertAlmostEqual(p["painting_group_summaries"][0]["geometric_coverage_percent"],
                               result["coverage"]["after_percent"])
        self.assertAlmostEqual(p["geometric_candidate_coverage_percent"],result["coverage"]["after_percent"])
        self.assertIsNone(p["painting_group_summaries"][0]["available_group_time_s"])

    def test_gpu_proposals_do_not_bypass_cpu_solver(self):
        group=source_groups([linear_stroke()],self.product,self.robot)[0][0]
        b=emulated_backend()
        def rejected(*args,**kwargs): return None,"NO_NUMERICAL_CANDIDATE"
        with patch("Automatic_Conveyor.axial_gpu_seed_batch",side_effect=lambda m,p,o,s,b,stop:s):
            found,_=search_windows(self.model,group,self.seed,self.velocity,self.acceleration,
                reference=.35,direction=np.array([1.,0,0]),speed=.03,painting_speed=.15,
                spacing=.005,xmin=0,xmax=.1,step=.005,budget=.5,
                stop=lambda:None,progress=lambda _:None,backend=b,solver=rejected)
        self.assertEqual(found,[])


if __name__=="__main__":
    unittest.main()
