"""AT5 budget regression tests with deterministic time; no ROS hardware."""
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
import sys

from AT5_Budget import AT5Budget
from AT4_Scene import AnalysisBudget, BudgetExceeded, MovingScene, scoped_at4_scene_class
from AT5_Scene import at5_scene_class
from Robot2_ATX_Scene import Robot2Scene
from Robot3_ATX_Scene import Robot3Scene


class Clock:
    def __init__(self):self.t=0.
    def __call__(self):return self.t
    def advance(self,seconds):self.t+=seconds


class AT5BudgetTests(unittest.TestCase):
    def test_complete_job_larger_than_at4_cap(self):
        clock=Clock();messages=[];b=AT5Budget(1200,clock=clock,log=messages.append)
        old_clock=Clock();old=AnalysisBudget(clock=old_clock)
        for count in (1769,1949,398):
            b.reserve_collision_samples(count)
            for _ in range(count):
                self.assertGreater(b.remaining(),21.)
                clock.advance(.8)
                b.record_collision_sample(.8)
        self.assertEqual(b.completed,4116)
        self.assertGreater(clock(),1800.)
        self.assertGreater(b.remaining(),51.)
        self.assertEqual(len(messages),3)
        old.reserve_collision_samples(4116)
        self.assertEqual(old.end,1800.)
        old_clock.advance(1800.)
        with self.assertRaisesRegex(BudgetExceeded,'AT4'):old.check()

    def test_adapts_to_slow_machine_and_does_not_double_count_rejected_grid(self):
        clock=Clock();b=AT5Budget(clock=clock)
        _,initial=b.reserve_collision_samples(2000)
        clock.advance(1.8);b.record_collision_sample(1.8)
        self.assertGreater(b.remaining(),initial)
        self.assertAlmostEqual(b.rate_s,2.7)
        self.assertEqual(b.pending,1999)
        b.reserve_collision_samples(27)
        self.assertEqual(b.pending,27)
        for i in range(27):
            clock.advance(.4);b.record_collision_sample(.4)
        self.assertEqual(b.pending,0);self.assertEqual(b.completed,28)
        with self.assertRaises(ValueError):b.record_collision_sample(.4)

    def test_hard_ceiling_cannot_be_extended_even_by_progress(self):
        clock=Clock();b=AT5Budget(clock=clock)
        b.reserve_collision_samples(30000)
        self.assertEqual(b.end,b.HARD_LIMIT_S)
        clock.advance(b.HARD_LIMIT_S-1.)
        b.record_collision_sample(.1)
        self.assertEqual(b.end,b.HARD_LIMIT_S)
        clock.advance(1.)
        with self.assertRaisesRegex(BudgetExceeded,'AT5 analysis time budget'):b.check()
        with self.assertRaises(BudgetExceeded):b.reserve_collision_samples(5)
        with self.assertRaises(BudgetExceeded):b.record_collision_sample(.1)
        b.cleanup=True
        self.assertEqual(b.remaining(),float('inf'))
        with self.assertRaises(ValueError):b.reserve_collision_samples(5)

    def test_service_stall_cannot_renew_deadline(self):
        clock=Clock();b=AT5Budget(clock=clock)
        b.reserve_collision_samples(1)
        deadline=b.end;clock.advance(deadline+1)
        with self.assertRaises(BudgetExceeded):b.record_collision_sample(deadline+1)
        self.assertEqual(b.end,deadline)
        self.assertEqual(b.completed,0)

    def test_three_robots_keep_mutation_guard_and_cleanup_access(self):
        for base in (MovingScene,scoped_at4_scene_class(Robot2Scene),scoped_at4_scene_class(Robot3Scene)):
            with self.subTest(base=base):
                clock=Clock();budget=AT5Budget(clock=clock)
                cls=at5_scene_class(base);scene=cls.__new__(cls)
                scene.budget=budget;scene.node=Mock()
                client=Mock(srv_name=scene.namespace+'/apply_planning_scene')
                client.wait_for_service.return_value=True
                future=client.call_async.return_value;future.done.return_value=True;future.result.return_value='restored'
                spin=Mock()
                with patch.dict(sys.modules,{'rclpy':SimpleNamespace(spin_until_future_complete=spin)}):
                    clock.advance(budget.end-20.)
                    with self.assertRaisesRegex(BudgetExceeded,'AT5 budget too short for another scene update'):
                        scene.call(client,object())
                    client.call_async.assert_not_called()
                    budget.cleanup=True
                    self.assertEqual(scene.call(client,object()),'restored')
                    client.call_async.assert_called_once()
                    self.assertEqual(spin.call_args.kwargs['timeout_sec'],15.)

if __name__=='__main__':unittest.main()
