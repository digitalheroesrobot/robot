"""Headless simulation of worker isolation gates and per-group scheduling."""
import copy
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"openarmx-painting-robot"))
from core.at3_parallel import scan_workers, same_context, isolated_command, isolated_env
from core.at3_worker import verify_isolation


def context():
    return dict(mode="hardware_free",model_sha256="a"*64,
                background={"allowed collision matrix":"abc","octomap":"def"},joints=[0.]*7)


class FakeWorker:
    def __init__(self,number,behaviour):
        self.number=number;self.behaviour=behaviour;self.cancelled=threading.Event()
        self.calls=[];self.closed=False
    def analyse(self,x,request):
        self.cancelled.clear()
        self.calls.append((x,request["group"]))
        start=time.perf_counter()
        result=self.behaviour(self,x)
        return dict(passed=result,stopped=self.cancelled.is_set(),pass_count=3 if result else 0,
                    elapsed_s=time.perf_counter()-start,analysis_s=.01,scene_s=.001)
    def cancel(self):self.cancelled.set()
    def close(self,force=False):self.closed=True;self.cancel()


class ParallelTests(unittest.TestCase):
    def test_context_must_match_model_collision_and_state(self):
        c=context()
        self.assertTrue(same_context(c,copy.deepcopy(c)))
        for key,value in [("mode","fake_hardware"),("model_sha256","b"*64),
                          ("background",{}),("joints",[.001]*7)]:
            other=copy.deepcopy(c);other[key]=value
            self.assertFalse(same_context(other,c),key)
        self.assertFalse(same_context({},c))

    def test_two_workers_run_different_x_concurrently_and_cancel_loser(self):
        barrier=threading.Barrier(2)
        def execute(w,x):
            barrier.wait(timeout=2.)
            if x==.6:return True
            w.cancelled.wait(timeout=2.)
            return False
        workers=[FakeWorker(i,execute) for i in (1,2)]
        winner,remaining,attempts=scan_workers(workers,[.5,.6,.7],{"group":1},lambda:False,lambda _:None)
        self.assertEqual(winner,.6)
        self.assertEqual(remaining,[.5,.7]) # no uncompleted work is discarded
        self.assertEqual([(w.calls[0][0],w.calls[0][1]) for w in workers],[(.5,1),(.6,1)])
        self.assertTrue(workers[0].cancelled.is_set())
        self.assertEqual(len(attempts),1)
        self.assertTrue(attempts[0]["passed"])

    def test_failed_worker_is_not_a_rejected_candidate(self):
        def execute(w,x):
            if x==.5:raise RuntimeError("MoveIt crashed")
            return False
        workers=[FakeWorker(i,execute) for i in (1,2)]
        winner,remaining,attempts=scan_workers(workers,[.5,.6,.7],{"group":2},lambda:False,lambda _:None)
        self.assertIsNone(winner)
        self.assertEqual(remaining,[.5])
        self.assertEqual({a["x_m"] for a in attempts},{.6,.7})
        self.assertTrue(workers[0].closed)

    def test_all_x_get_full_candidate_analysis_if_none_pass(self):
        workers=[FakeWorker(i,lambda w,x:False) for i in (1,2)]
        xs=[.5,.6,.7,.8,.9]
        winner,remaining,attempts=scan_workers(workers,xs,{"group":3},lambda:False,lambda _:None)
        self.assertIsNone(winner);self.assertEqual(remaining,[])
        self.assertCountEqual([a["x_m"] for a in attempts],xs)
        self.assertTrue(all(g==3 for w in workers for _,g in w.calls))
        # Same pool is reused for next group without combining its trajectories.
        scan_workers(workers,[.4,.2],{"group":4},lambda:False,lambda _:None)
        self.assertCountEqual([x for w in workers for x,g in w.calls if g==4],[.4,.2])

    def test_operator_stop_leaves_candidates_untested(self):
        event=threading.Event()
        def execute(w,x):
            event.set();w.cancelled.wait(timeout=2.);return False
        workers=[FakeWorker(i,execute) for i in (1,2)]
        winner,remaining,attempts=scan_workers(workers,[.5,.6,.7],{"group":1},event.is_set,lambda _:None)
        self.assertIsNone(winner);self.assertEqual(remaining,[.5,.6,.7]);self.assertEqual(attempts,[])

    def test_isolation_fails_before_ros_on_shared_namespace(self):
        cfg=dict(host_namespaces={k:"host-"+k for k in ("net","ipc","mnt","pid")},host_shm_device=10)
        with patch("core.at3_worker.os.readlink",return_value="host-net"):
            with self.assertRaisesRegex(RuntimeError,"host net"):verify_isolation(cfg)
        with patch("core.at3_worker.os.readlink",return_value="private"), \
             patch("core.at3_worker.os.stat",return_value=SimpleNamespace(st_dev=10)):
            with self.assertRaisesRegex(RuntimeError,"shared-memory"):verify_isolation(cfg)
        with patch("core.at3_worker.os.readlink",return_value="private"), \
             patch("core.at3_worker.os.stat",return_value=SimpleNamespace(st_dev=20)), \
             patch("core.at3_worker.socket.if_nameindex",return_value=[(1,"lo"),(2,"eth0")]):
            with self.assertRaisesRegex(RuntimeError,"non-loopback"):verify_isolation(cfg)

    def test_worker_setup_uses_private_namespaces_and_localhost(self):
        cmd=isolated_command(Path("worker.py"),Path("/tmp/test"))
        for flag in ("--net","--ipc","--pid","--mount","--kill-child=SIGKILL"):
            self.assertIn(flag,cmd)
        self.assertIn("tmpfs /dev/shm"," ".join(cmd))
        with patch.dict("os.environ",{"ROS_DOMAIN_ID":"25","ROS_DISCOVERY_SERVER":"example"}):
            env=isolated_env(Path("/tmp/test"),2)
        self.assertEqual(env["ROS_DOMAIN_ID"],"72")
        self.assertEqual(env["ROS_LOCALHOST_ONLY"],"1")
        self.assertNotIn("ROS_DISCOVERY_SERVER",env)


if __name__=="__main__":unittest.main()
