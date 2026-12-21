"""Headless AT2 parallel orchestration and result-contract tests."""
import copy
from pathlib import Path
import sys
import threading
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"openarmx-painting-robot"))
from core.at2_parallel import run_workers, parallel_confirmed_groups, worker_count, LiveWorkerLog
from core.at2_worker import analyse_job
from core.trajectory_x_search import ordered_groups, search
from core.confirmed_world_x import FIELD


def context():
    return dict(mode="hardware_free",model_sha256="a"*64,background={"world":"abc"},joints=[0.]*7)


def rows(g):
    return [dict(group_id=g,stroke_id=g,**{FIELD:.4+g*.1},
        nozzle_point_product=[float(i),0.,50.],quaternion_product_xyzw=[0.,0.,0.,1.])
        for i in range(3)]


def full_result(records,x,passed=True):
    ids=list(range(1,len(records)+1))
    return dict(input_count=len(records),pass_count=len(records),fail_count=0,unprocessed_count=0,
        product_world_x_m=x,stopped=False,painting_plan_error=None if passed else "Dynamic limit",
        results=[dict(index=i,status="PASS",group_id=1,product_position_source_units=r["nozzle_point_product"],
             product_quaternion_xyzw=r["quaternion_product_xyzw"],corrected=False) for i,r in enumerate(records)],
        painting_plan=dict(robot="robot1",status="JOINT_GEOMETRY_ONLY",world_x_m=x,
            sections=[dict(section=1,source_rows=ids,poses=[[0.]*7]*len(ids),segments=[dict(kind="paint")])]),
        fixed_x_dynamics=dict(sections=[dict(section=1,source_rows=ids,status="PREFLIGHT_PASSED" if passed else "GEOMETRY_ONLY",
            reason=None if passed else "Dynamic limit",timing={"duration_s":1.})]),fixed_x_hole_indices=[])


class Scene:
    runtime_mode="hardware_free"
    def __init__(self,base=None):
        self.target=None; self.base=base; self.restored=False;self.ctx=context()
    def place(self,t): self.target=t.copy()
    def parallel_context(self): return copy.deepcopy(self.ctx)
    def verify(self): pass
    def __enter__(self): return self
    def __exit__(self,*_): self.restored=True


class FakeWorker:
    def __init__(self,number,work):
        self.number=number; self.work=work; self.cancel_event=threading.Event()
        self.closed=False; self.calls=[]
    def analyse(self,x,req):
        self.calls.append(req["job_index"])
        return self.work(self,x,req)
    def cancel(self):self.cancel_event.set()
    def close(self,force=False):self.closed=True;self.cancel()


def outcome(x,req,passed=True):
    return dict(job_index=req["job_index"],context=context(),passed=passed,stopped=False,
        elapsed_s=.1,analysis_s=.09,scene_s=.01,result=full_result(req["records"],x,passed),
        compute_logs=["[COMPUTE] active=CPU"])


def make_jobs(n=3):
    return [dict(group_id=i,confirmed_x_m=.4+i*.1,request=dict(job_index=i-1,records=rows(i)))
            for i in range(1,n+1)]


class AT2ParallelTests(unittest.TestCase):
    def test_live_worker_log_incremental_utf8_and_no_previous_job(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"worker.log"
            path.write_bytes(b"previous group\n")
            logs=[]
            reader=LiveWorkerLog(path,"group 2: ",logs.append)
            with path.open("ab") as file:
                file.write("GPU active; angle 45°".encode("utf-8")[:-1])
            reader.poll()
            self.assertEqual(logs,[])
            with path.open("ab") as file:
                file.write("°".encode("utf-8")[-1:]+b"\n")
                file.write(b"Group 2 waypoint 1: original x,y,z,qx,qy,qz,qw=(...)\n")
                file.write(b"final result")
            reader.poll()
            self.assertEqual(logs,["group 2: GPU active; angle 45°"])
            reader.poll(final=True)
            self.assertEqual(logs[-2:],
                ["group 2: final result","group 2: 1 verbose waypoint pose lines omitted from live view."])
            reader.poll(final=True)
            self.assertEqual(len(logs),3)

    def test_progress_arrives_before_worker_finishes(self):
        with tempfile.TemporaryDirectory() as directory:
            logs=[]
            event=threading.Event()
            def work(w,x,request):
                with w.log_path.open("ab") as file:
                    file.write(b"[COMPUTE] GPU active\n")
                if not event.wait(3.):
                    raise RuntimeError("Live progress did not reach parent")
                return outcome(x,request)
            workers=[FakeWorker(i,work) for i in (1,2)]
            for w in workers:
                w.log_path=Path(directory)/f"{w.number}.log"
                w.log_path.touch()
            def log(line):
                logs.append(line)
                if "GROUP" in line and "[COMPUTE] GPU active" in line:
                    event.set()
            result=run_workers(workers,make_jobs(2),lambda:False,log)
            self.assertEqual(len(result),2)
            self.assertTrue(event.is_set())
            self.assertEqual(sum("[COMPUTE] GPU active" in line for line in logs),2)

    def test_concurrent_independent_groups_all_collected(self):
        barrier=threading.Barrier(2)
        def work(w,x,req):
            if req["job_index"]<2:barrier.wait(timeout=2.)
            return outcome(x,req)
        workers=[FakeWorker(i,work) for i in (1,2)]
        jobs=make_jobs(5)
        result=run_workers(workers,jobs,lambda:False,lambda _:None)
        self.assertEqual(sorted(result),list(range(5)))
        self.assertCountEqual([i for w in workers for i in w.calls],list(range(5)))

    def test_worker_crash_leaves_group_for_serial_retry(self):
        def work(w,x,req):
            if req["job_index"]==0:raise RuntimeError("crash")
            return outcome(x,req)
        workers=[FakeWorker(i,work) for i in (1,2)]
        result=run_workers(workers,make_jobs(),lambda:False,lambda _:None)
        self.assertEqual(sorted(result),[1,2])
        self.assertTrue(workers[0].closed)

    def test_wrong_group_identity_never_admitted(self):
        def work(w,x,req):
            r=outcome(x,req)
            if req["job_index"]==0:r["job_index"]=1
            return r
        result=run_workers([FakeWorker(i,work) for i in (1,2)],make_jobs(),lambda:False,lambda _:None)
        self.assertNotIn(0,result)

    def test_cancel_stops_workers_and_drops_results(self):
        event=threading.Event()
        def work(w,x,req):
            event.set();w.cancel_event.wait(timeout=2.)
            return dict(stopped=True)
        workers=[FakeWorker(i,work) for i in (1,2)]
        result=run_workers(workers,make_jobs(),event.is_set,lambda _:None)
        self.assertEqual(result,{})
        self.assertTrue(workers[0].cancel_event.is_set())

    def test_same_scene_full_pipeline_no_at3_shortcut(self):
        scene=Scene()
        job=dict(x=.7,token="x",job_index=0,axis=[1.,0.,0.],current=.5,
                 context=context(),records=rows(1),source_unit="mm",product_transform=np.eye(4),
                 kwargs=dict(fixed_x_filter=True,robot_name="robot1"))
        def analyse(records,*args,**kwargs):
            self.assertFalse(kwargs["at3_complete_only"])
            np.testing.assert_allclose(kwargs["robot_product_transform"][:3,3],[.2,0.,0.])
            return full_result(records,.7)
        stop=threading.Event()
        r=analyse_job(scene,np.eye(4),job,stop,ROOT/"reachability",analyse)
        self.assertTrue(r["passed"])
        self.assertEqual(r["result"]["painting_plan"]["world_x_m"],.7)

    def collect(self,work,scene=None):
        scene=scene or Scene()
        class Pool:
            def __init__(self,*args):self.workers=[FakeWorker(i,work) for i in (1,2)]
            def close(self):pass
        records=rows(1)+rows(2)+rows(3)
        return parallel_confirmed_groups(ordered_groups(records),scene,ROOT/"reachability",
            np.zeros((3,3)),np.array([[0,1,2]]),np.eye(4),np.array([1.,0.,0.]),.5,
            np.eye(4),"mm",{"fixed_x_max_tilt_deg":45.},True,lambda _:None,lambda:False,
            pool_factory=Pool,count=2)

    def test_reports_preserve_order_and_at4_original_constraints(self):
        r=self.collect(lambda w,x,req:outcome(x,req,req["job_index"]!=1))
        self.assertEqual([k[2] for k in r],[1,2,3])
        self.assertIsNone(list(r.values())[1]["selected_x_m"])
        np.testing.assert_allclose([list(r.values())[i]["selected_x_m"] for i in (0,2)],[.5,.7])
        job=next(iter(r.values()))["validated_job"]
        self.assertEqual(job["source_records"],rows(1))
        self.assertEqual(job["approved_tilt_deg"],45.)
        self.assertEqual(job["records"][0]["_fixed_x_dynamic_status"],"PREFLIGHT_PASSED")

    def test_primary_context_change_drops_every_worker_outcome(self):
        scene=Scene()
        def work(w,x,req):
            r=outcome(x,req)
            scene.ctx["model_sha256"]="b"*64
            return r
        self.assertEqual(self.collect(work,scene),{})

    def test_worker_context_mismatch_is_serial_retry(self):
        def work(w,x,req):
            r=outcome(x,req)
            if req["job_index"]==1:r["context"]["background"]={"world":"changed"}
            return r
        self.assertEqual([key[2] for key in self.collect(work)],[1,3])

    def test_worker_count_and_fake_hardware_fallback(self):
        with patch.dict("os.environ",{"OPENARMX_AT2_WORKERS":"0"}):
            self.assertEqual(worker_count(10),0)
        scene=Scene();scene.runtime_mode="fake_hardware"
        self.assertEqual(self.collect(lambda *_:self.fail("Worker launched"),scene),{})

    def test_benchmark_identical_input_and_serial_result_precedence(self):
        records=rows(1)+rows(2)+rows(3)
        class Primary(Scene):
            def __init__(self,*_):super().__init__()
        parallel=self.collect(lambda w,x,req:outcome(x,req))
        calls=[];logs=[]
        def analyse(records,*args,**kw):
            calls.append(records[0]["group_id"])
            return full_result(records,kw["product_world_x_m"],records[0]["group_id"]!=3)
        ctx=dict(vertices_m=np.zeros((3,3)),faces=np.array([[0,1,2]]),
                 world_product=np.eye(4),world_robot=np.eye(4))
        with patch("core.trajectory_reachability.analyze_interactive_trajectory",analyse), \
             patch("core.trajectory_x_search.SceneSession",Primary), \
             patch("core.at2_parallel.parallel_confirmed_groups",return_value=parallel), \
             patch.dict("os.environ",{"OPENARMX_AT2_BENCHMARK":"1"}):
            r=search(records,np.eye(4),"mm",ROOT/"reachability",robot_product_transform=np.eye(4),
                product_world_x_m=0.,world_x_robot_direction=np.array([1.,0.,0.]),search_context=ctx,
                robot_name="robot1",fixed_x_filter=True,confirmed_only=True,retain_jobs=True,
                progress_callback=logs.append)
        self.assertEqual(calls,[1,2,3])
        self.assertIsNone(r["groups"][-1]["selected_x_m"])
        self.assertTrue(any("[AT2 BENCHMARK] sequential=" in line and "same group coverage=False" in line for line in logs))

    def test_worker_count_memory_budget(self):
        with patch.dict("os.environ",{"OPENARMX_AT2_WORKERS":"4"}), \
             patch("core.at2_parallel.available_memory",return_value=5*1024**3), \
             patch("core.at2_parallel.os.sched_getaffinity",return_value=set(range(16))):
            self.assertEqual(worker_count(9),1)

    def test_search_retries_only_missing_groups_and_retains_order(self):
        records=rows(1)+rows(2)+rows(3)
        # Use a proper injected type instance for the production gate.
        class Primary(Scene): 
            def __init__(self,*_): super().__init__()
        complete=self.collect(lambda w,x,req:outcome(x,req))
        complete.pop(("route","",2))
        serial=[]
        def analyse(records,*args,**kw):
            serial.append(records[0]["group_id"])
            return full_result(records,kw["product_world_x_m"])
        ctx=dict(vertices_m=np.zeros((3,3)),faces=np.array([[0,1,2]]),
                 world_product=np.eye(4),world_robot=np.eye(4))
        with patch("core.trajectory_reachability.analyze_interactive_trajectory",analyse), \
             patch("core.trajectory_x_search.SceneSession",Primary), \
             patch("core.at2_parallel.parallel_confirmed_groups",return_value=complete):
            r=search(records,np.eye(4),"mm",ROOT/"reachability",robot_product_transform=np.eye(4),
                product_world_x_m=0.,world_x_robot_direction=np.array([1.,0.,0.]),search_context=ctx,
                robot_name="robot1",fixed_x_filter=True,confirmed_only=True,retain_jobs=True)
        self.assertEqual(serial,[2])
        self.assertEqual([g["group_id"] for g in r["groups"]],[1,2,3])
        self.assertTrue(all(g.get("validated_job") for g in r["groups"]))


if __name__=="__main__":unittest.main()
