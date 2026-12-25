"""Headless AT4 progress tests. No ROS runtime or scene mutation."""
import threading
import unittest
import numpy as np

from AT4_Planner import schedule_atx, PlanRejected
from AT4_Progress import ValidationProgress
import test_at4_planner as fixtures


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.fixture=fixtures.AT4Tests()
        self.fixture.setUp()

    def schedule(self, callback, progress=None):
        f=self.fixture
        return schedule_atx(f.inputs(),f.model,f.limits,f.initial,f.settings,callback,
                            ik=fixtures.exact_ik,progress=progress)

    def test_progress_does_not_change_checked_samples_or_motion(self):
        old,new=[],[]
        def record(target):
            def check(x,q):
                target.append((x,*q))
                return True
            return check
        baseline,settings=self.schedule(record(old))
        messages=[]
        with ValidationProgress(messages.append,interval=.01) as progress:
            observed,chosen=self.schedule(record(new),progress)
        np.testing.assert_array_equal(new,old)
        self.assertEqual(chosen,settings)
        self.assertEqual(progress.attempted,len(new))
        self.assertEqual(progress.completed,len(new))
        self.assertEqual(progress.valid,len(new))
        self.assertEqual(progress.rejected,0)
        self.assertEqual(progress.aborted,0)
        self.assertEqual(len(baseline),len(observed))
        for (start,plan,_),(start2,plan2,_) in zip(baseline,observed):
            self.assertEqual(start,start2)
            np.testing.assert_array_equal(plan["spline"].x,plan2["spline"].x)
            np.testing.assert_array_equal(plan["spline"].c,plan2["spline"].c)
        for label in ("approach/transfer collision validation","painting collision validation",
                      "Final stopping collision validation","FK samples=","surface checks="):
            self.assertTrue(any(label in m for m in messages),label)
        self.assertTrue(any("collision checks completed="+str(len(new)) in m for m in messages))
        self.assertFalse(progress.thread.is_alive())

    def test_heartbeat_continues_while_main_thread_waits_for_service(self):
        messages=[]
        heartbeat=threading.Event()
        def log(msg):
            messages.append(msg)
            if "running" in msg and "in-flight=1" in msg and "/check_state_validity" in msg:
                heartbeat.set()
        with ValidationProgress(log,interval=.01) as progress:
            with progress.stage("Moving collision",1):
                progress.collision_started()
                progress.detail("waiting for /check_state_validity")
                # Simulate a synchronous service call making no progress.
                self.assertTrue(heartbeat.wait(2.))
                progress.collision_finished(True)
        self.assertTrue(any("samples=1/1 (100.0%)" in m for m in messages))
        self.assertFalse(progress.thread.is_alive())

    def test_rejected_collision_remains_rejected(self):
        messages=[]
        with ValidationProgress(messages.append) as progress:
            with self.assertRaisesRegex(PlanRejected,"initial state collision"):
                self.schedule(lambda *_:False,progress)
        self.assertEqual((progress.attempted,progress.completed,progress.rejected),(1,1,1))
        self.assertTrue(any("interrupted" in m and "rejected=1" in m for m in messages))

    def test_service_exception_remains_exception(self):
        def fail(*_): raise TimeoutError("Service timeout")
        with ValidationProgress(lambda _:None) as progress:
            with self.assertRaisesRegex(TimeoutError,"Service timeout"):
                self.schedule(fail,progress)
        self.assertEqual((progress.attempted,progress.completed,progress.aborted),(1,0,1))
        self.assertFalse(progress.thread.is_alive())


if __name__=="__main__":
    unittest.main()
