"""Synthetic independent-pose and CAD regression; no ROS hardware."""
import sys
from pathlib import Path
import unittest
import threading
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from ATX_Pose_Feasibility import scan, intervals, x_grid
from Compute_Backend import ComputeBackend
from core.standard_waypoints import generate

class SimModel:
    center=np.zeros(7)
    lower=np.full(7,-2.)
    upper=np.full(7,2.)
    def fk(self,q): return np.asarray(q[:3]),np.eye(3),None,None
    def solve(self,p,r,seed):
        if abs(p[0])>1.01: return None
        q=np.r_[p,np.zeros(4)]
        return q,0.,0.,0.
    def seeds(self,current,count):
        yield current
        yield self.center

class Scene:
    arm=np.zeros(7)
    def __init__(self): self.verified=[]; self.x=None
    def place(self,m): self.x=round(float(m[0,3]),6)
    def valid(self,q): return abs(self.x-.5)>1e-8 and q[1]<.5
    def verify(self): self.verified.append(self.x)

def pose(y):
    return dict(nozzle_mm=[0.,float(y),0.],quat_xyzw=[0.,0.,0.,1.])

class TestATX(unittest.TestCase):
    def test_parallel_scan_independent_collision_and_intervals(self):
        product=np.eye(4); product[0,3]=.9
        cpu=ComputeBackend("cpu",log=lambda _:None)
        def run(workers):
            scene=Scene()
            result=scan(SimModel(),[pose(0),pose(1000)],product,np.eye(4),0,1,.25,scene,
                        workers=workers,backend=cpu,envelope=False,progress=lambda _:None)
            self.assertEqual(set(scene.verified),{0,.25,.5,.75,1.})
            self.assertTrue(result["complete"])
            self.assertFalse(result["executable"])
            self.assertEqual(result["sampled_intervals"],[[[0,.25],[.75,1]],[]])
            for station in result["stations"]:
                for row in station["solutions"]:
                    self.assertAlmostEqual(row["joints_rad"][0],station["x_m"])
            return result["sampled_intervals"]
        self.assertEqual(run(1),run(2))
    def test_fast_engine_exact_result_and_less_ik_work(self):
        class BranchModel(SimModel):
            def __init__(self):self.calls=0
            def seeds(self,current,count):
                for n in range(4):
                    seed=np.zeros(7);seed[4]=n*.25
                    yield seed
            def solve(self,p,r,seed):
                self.calls+=1
                q=np.r_[p,0.,seed[4],0.,0.]
                return q,0.,0.,0.
        class BatchScene(Scene):
            def __init__(self):
                super().__init__();self.calls=0;self.batches=0
            def valid(self,q):
                self.calls+=1
                return q[4]>=.25
            def valid_many(self,qs):
                self.batches+=1
                return [self.valid(q) for q in qs]
        results=[];counts=[]
        poses=[dict(nozzle_mm=[0.,float(y),30.],quat_xyzw=[0.,0.,0.,1.]) for y in range(40)]
        for engine in ("v1","v2"):
            model=BranchModel();scene=BatchScene()
            r=scan(model,poses,np.eye(4),np.eye(4),0.,.1,.05,scene,
                workers=1,backend=ComputeBackend("cpu",log=lambda _:None),envelope=False,
                progress=lambda _:None,engine=engine)
            results.append(r);counts.append(model.calls)
            self.assertTrue(r["complete"])
            self.assertEqual(set(scene.verified),{0.,.05,.1})
        self.assertEqual(results[0]["stations"],results[1]["stations"])
        self.assertEqual(results[0]["sampled_intervals"],results[1]["sampled_intervals"])
        self.assertLess(counts[1],counts[0]*.75)
        self.assertGreater(scene.batches,0)

    def test_fast_gpu_batching_same_admission_and_fallback(self):
        from types import SimpleNamespace
        poses=[dict(nozzle_mm=[0.,float(y),30.],quat_xyzw=[0.,0.,0.,1.]) for y in range(145)]
        outputs=[];calls=[]
        for engine in ("v1","v2"):
            sizes=[]
            def gpu(model,p,r,seeds,backend,stop):
                sizes.append(len(p))
                return np.column_stack((p,np.zeros((len(p),4))))
            backend=SimpleNamespace(cp=object(),name="GPU",gpu_calls=0)
            with patch("ATX_Pose_Feasibility.axial_gpu_seed_batch",side_effect=gpu):
                result=scan(SimModel(),poses,np.eye(4),np.eye(4),0.,.05,.05,Scene(),
                    workers=1,backend=backend,envelope=False,progress=lambda _:None,engine=engine)
            outputs.append(result);calls.append(sizes)
        self.assertEqual(outputs[0]["stations"],outputs[1]["stations"])
        self.assertEqual(outputs[0]["sampled_intervals"],outputs[1]["sampled_intervals"])
        self.assertIn(128,calls[1]);self.assertLess(len(calls[1]),len(calls[0]))
        with patch("ATX_Pose_Feasibility.axial_gpu_seed_batch",return_value=[]):
            r=scan(SimModel(),poses,np.eye(4),np.eye(4),0.,.05,.05,Scene(),
                    workers=1,backend=backend,envelope=False,progress=lambda _:None,engine="v2")
        self.assertEqual(r["stations"],outputs[0]["stations"])

    def test_incomplete_collision_batch_never_passes(self):
        class Missing(Scene):
            def valid_many(self,qs):return []
        with self.assertRaisesRegex(RuntimeError,"Incomplete ATX collision batch"):
            scan(SimModel(),[pose(0.)],np.eye(4),np.eye(4),0.,.1,.05,Missing(),
                 workers=1,backend=ComputeBackend("cpu",log=lambda _:None),envelope=False,
                 progress=lambda _:None,engine="v2")

    def test_collision_requests_bounded_order_and_missing_response(self):
        from ATX_Pose_Feasibility import collision_requests
        from types import SimpleNamespace as NS
        class Future:
            def __init__(self,value):self.value=value;self.ready=False
            def done(self):return self.ready
            def result(self):return NS(valid=self.value) if self.ready else None
        class Client:
            srv_name="/check_state_validity"
            def __init__(self):self.active=0;self.max_active=0;self.sent=[]
            def wait_for_service(self,timeout_sec):return True
            def call_async(self,request):
                self.sent.append(request);self.active+=1
                self.max_active=max(self.active,self.max_active)
                return Future(request%2==0)
        client=Client()
        def spin(node,future,timeout_sec):
            self.assertGreaterEqual(timeout_sec,0.)
            self.assertLessEqual(timeout_sec,15.)
            future.ready=True;client.active-=1
        with patch.dict(sys.modules,{"rclpy":NS(spin_until_future_complete=spin)}):
            values=collision_requests(None,None,client,lambda q:q,list(range(70)),lambda:None)
        self.assertEqual(values,[i%2==0 for i in range(70)])
        self.assertEqual(client.sent,list(range(70)))
        self.assertEqual(client.max_active,4);self.assertEqual(client.active,0)
        with patch.dict(sys.modules,{"rclpy":NS(spin_until_future_complete=lambda *a,**k:None)}):
            with self.assertRaisesRegex(RuntimeError,"Service timeout"):
                collision_requests(None,None,Client(),lambda q:q,[0],lambda:None)

    def test_collision_slow_reply_drains_and_switches_to_serial(self):
        from ATX_Pose_Feasibility import collision_requests
        from types import SimpleNamespace as NS
        class Future:
            def __init__(self,q):self.q=q;self.calls=0;self.ready=False
            def done(self):return self.ready
            def result(self):return NS(valid=self.q%2==0)
        class Client:
            srv_name="/check_state_validity"
            def __init__(self):self.requests=[]
            def wait_for_service(self,timeout_sec):return True
            def call_async(self,q):
                f=Future(q);self.requests.append(f);return f
        client=Client();scene=Scene();logs=[]
        def spin(node,f,timeout_sec):
            f.calls+=1
            f.ready=f.q!=0 or f.calls>=2
        with patch.dict(sys.modules,{"rclpy":NS(spin_until_future_complete=spin)}):
            values=collision_requests(None,scene,client,lambda q:q,list(range(10)),lambda:None,progress=logs.append)
        self.assertEqual(values,[i%2==0 for i in range(10)])
        self.assertEqual([f.q for f in client.requests],list(range(10)))
        self.assertEqual(scene._atx_collision_window,1)
        self.assertTrue(all(f.done() for f in client.requests))
        self.assertTrue(any("slow reply" in log for log in logs))

    def test_missing_reply_retries_only_after_drain(self):
        from ATX_Pose_Feasibility import collision_requests
        from types import SimpleNamespace as NS
        class Client:
            srv_name="/check_state_validity"
            def __init__(self):self.calls=[]
            def wait_for_service(self,timeout_sec):return True
            def call_async(self,q):
                self.calls.append(q)
                answer=None if self.calls.count(q)==1 and q==1 else NS(valid=True)
                return NS(done=lambda:True,result=lambda:answer)
        client=Client();scene=Scene()
        with patch.dict(sys.modules,{"rclpy":NS(spin_until_future_complete=lambda *a,**k:None)}):
            self.assertEqual(collision_requests(None,scene,client,lambda q:q,[0,1,2],lambda:None),[True]*3)
        self.assertEqual(client.calls,[0,1,2,1])
        self.assertEqual(scene._atx_collision_window,1)

    def test_persistent_timeout_preserves_only_verified_station(self):
        from ATX_Pose_Feasibility import CollisionServiceInterrupted
        class TimedOut(Scene):
            def valid_many(self,qs):
                if self.verified:raise CollisionServiceInterrupted("Service timeout")
                return [True]*len(qs)
        scene=TimedOut()
        result=scan(SimModel(),[pose(0.)],np.eye(4),np.eye(4),0.,.1,.05,scene,
            workers=1,backend=ComputeBackend("cpu",log=lambda _:None),envelope=False,progress=lambda _:None)
        self.assertFalse(result["complete"])
        self.assertIn("Service timeout",result["interruption_reason"])
        self.assertEqual(len(scene.verified),1)
        self.assertEqual(sum(len(x["solutions"]) for x in result["stations"]),1)
        self.assertEqual(result["sampled_intervals"],[[[scene.verified[0],scene.verified[0]]]])

    def test_hole_ik_only_never_calls_collision_or_mutates_scene(self):
        from types import SimpleNamespace as NS
        class NoScene(Scene):
            def place(self,m):raise AssertionError("no X scene writes in hole ATX")
            def verify(self):raise AssertionError("no per-station scene checks")
            def valid(self,q):raise AssertionError("collision must wait for AT2")
            def valid_many(self,qs):raise AssertionError("collision must wait for AT2")
        controls=[dict(pose(y),hole_route=True,face=-1,surface_id=-1,group_id=1,
                       surface_mm=[0.,float(y),0.]) for y in (0,300)]
        results=[]
        for engine in ("v1","v2"):
            result=scan(SimModel(),controls,np.eye(4),np.eye(4),0.,1.5,.5,NoScene(),
                workers=1,backend=ComputeBackend("cpu",log=lambda _:None),envelope=False,
                progress=lambda _:None,engine=engine,hole_ik_only=True)
            self.assertEqual(result["status"],"ATX_HOLE_IK_PROVISIONAL")
            self.assertEqual(result["collision_validation"],"DEFERRED_TO_AT2")
            self.assertFalse(result["executable"])
            self.assertTrue(result["complete"])
            self.assertEqual(result["sampled_intervals"],[[[0.,1.]],[[0.,1.]]])
            results.append(result)
        self.assertEqual(results[0]["stations"],results[1]["stations"])
        def gpu(model,positions,rotations,seeds,backend,stop):
            return np.column_stack((positions,np.zeros((len(positions),4))))
        with patch("ATX_Pose_Feasibility.axial_gpu_seed_batch",side_effect=gpu):
            r=scan(SimModel(),controls,np.eye(4),np.eye(4),0.,1.,.5,NoScene(),
                workers=1,backend=NS(cp=object(),name="GPU",gpu_calls=1),envelope=False,
                progress=lambda _:None,hole_ik_only=True)
        self.assertEqual(r["sampled_intervals"],[[[0.,1.]],[[0.,1.]]])

    def test_hole_ik_only_rejects_unmarked_or_mixed_controls(self):
        valid=dict(pose(0),hole_route=True,face=-1,surface_id=-1,group_id=1,
                   surface_mm=[0.,0.,0.])
        for bad in (pose(0),dict(valid,face=0),dict(valid,surface_mm=[0.,0.,50.])):
            with self.assertRaises(ValueError):
                scan(SimModel(),[valid,bad],np.eye(4),np.eye(4),0.,1.,.5,Scene(),
                    workers=1,envelope=False,progress=lambda _:None,hole_ik_only=True)

    def test_fast_scene_keeps_original_runtime_and_fingerprint_checks(self):
        from ATX_Pose_Feasibility import _fast_scene_class
        from AT3_Scene import Session
        from AT4_Scene import MovingScene
        cls=_fast_scene_class()
        self.assertIs(cls.call,Session.call)
        self.assertIs(cls.verify_fake,Session.verify_fake)
        self.assertIs(cls.fingerprint,Session.fingerprint)
        self.assertIs(cls.place,MovingScene.place)

    def test_budget_and_grid(self):
        result=scan(SimModel(),[pose(0)],np.eye(4),np.eye(4),0,1,.25,Scene(),
            workers=1,backend=ComputeBackend("cpu",log=lambda _:None),envelope=False,budget_s=0,progress=lambda _:None)
        self.assertFalse(result["complete"])
        self.assertEqual(result["sampled_intervals"],[[]])
        np.testing.assert_allclose(x_grid(0,1,.3),[0,.3,.6,.9,1])
        self.assertEqual(intervals([0,1,2,3],[0,2,3]),[[0,0],[2,3]])
    def test_standard_preview_before_scan_and_cancel(self):
        from core.trajectory_x_pose import generate_and_scan
        event=threading.Event()
        controls=[dict(pose_id=1,group_id=2,nozzle_mm=[0.,0.,50.])]
        shown=[]
        def preview(poses):
            shown.extend(poses)
            event.set()
        with patch("core.trajectory_x_pose.generate_sparse_controls",return_value=(controls,{})), \
             patch("core.trajectory_x_pose.subprocess.Popen") as spawn:
            with self.assertRaisesRegex(RuntimeError,"ATX cancelled"):
                generate_and_scan(None,None,None,None,[1],{},5.,np.eye(4),np.eye(4),{},event,
                    directory="unused",surface_groups={1:2},methods={1:"auto"},tilt_deg=45.,
                    progress_callback=lambda _:None,preview_callback=preview)
        self.assertEqual(shown,controls)
        spawn.assert_not_called()

    def test_atx_uses_repaired_standard_geometry_and_control_indices(self):
        from core.trajectory_x_pose import generate_sparse_controls
        def point(x,face):
            return dict(nozzle=np.array([x,0.,50.]),surface=np.array([x,0.,0.]),
                        normal=np.array([0.,0.,1.]),quat=np.array([1.,0.,0.,0.]),face=face)
        geometry=dict(strokes=[
            dict(patch_id=41,points=[point(0.,0),point(5.,0),point(10.,0)],control_indices=[0,2]),
            dict(patch_id=8,points=[point(20.,1),point(25.,1),point(30.,1)],control_indices=[0,2],
                 coverage_repair=True)],rejected={"occluded":2})
        captured=[]
        with patch("core.trajectory_x_pose.generate_standard_geometry",return_value=(geometry,None,None,None)) as shared:
            poses,rejected=generate_sparse_controls(None,None,None,None,[41,8],{},5.,
                surface_groups={41:1,8:1},methods={41:"auto",8:"auto"},tilt_deg=45.,
                stop=lambda:None,progress_callback=lambda _:None,geometry_callback=captured.append)
        shared.assert_called_once()
        self.assertEqual([p["surface_id"] for p in poses],[41,41,8,8])
        self.assertEqual([p["standard_point_index"] for p in poses],[0,2,0,2])
        self.assertEqual(captured,[geometry])
        self.assertEqual(rejected,{"occluded":2})

    def test_sparse_actual_surface_samples(self):
        class Clear:
            def visible(self,origin,targets): return [True]*len(targets)
            def collides(self,*_): return False
            def closest_point(self,p): return p,0,50.
        class Gap:
            def too_close(self,*_): return False
        v=np.array([[0,0,0],[100,0,0],[100,60,0],[0,60,0]],float)
        f=np.array([[0,1,2],[0,2,3]])
        profile=dict(standoff_mm=50.,spray_cone_angle_deg=50.,overlap_percent=50.)
        args=(v,f,[1,1],[True,True],[1],profile,5.)
        dense=generate(*args,surface=Clear(),clearance=Gap())
        sparse=generate(*args,surface=Clear(),clearance=Gap(),independent_poses=True)
        count=lambda r:sum(len(s["points"]) for s in r["strokes"])
        self.assertLess(count(sparse),count(dense))
        self.assertGreater(count(sparse),0)
        for s in sparse["strokes"]:
            for p in s["points"]:
                self.assertAlmostEqual(np.linalg.norm(p["nozzle"]-p["surface"]),50.)
                self.assertGreaterEqual(p["face"],0)

if __name__=="__main__": unittest.main()
