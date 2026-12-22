"""ROS-free tests of the AT4 direct simulation trajectory."""
import ast
from dataclasses import replace
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"openarmx-control/scripts"))
from openarmx_at4_execute import prepare,paint_plan,PlanRejected,CollisionRejected
from openarmx_at4_replay import Sample


class LinearModel:
    lower=np.full(7,-2.)
    upper=np.full(7,2.)
    def fk(self,q):
        return np.array(q[:3]),np.eye(3)


def samples(start=0., group="1", base=.1):
    return [Sample(float(t),.41+.03*t,(base+.01*(t-start),0.,0.,0.,0.,0.,1.),
                   group,(base+.01*(t-start),0.,0.,0.,0.,0.,0.),170.)
            for t in np.linspace(start,start+1.,21)]


class DirectControllerTests(unittest.TestCase):
    def setUp(self):
        self.model=LinearModel()
        self.limits=(np.full(7,2.),np.full(7,25.),np.full(7,np.inf))
        self.initial=np.zeros(7)

    def test_fixed_paint_clock_and_continuous_transfer(self):
        source=samples()+samples(2., "2", .13)
        checks=[]
        def collision(x,q):
            checks.append(x)
            return True
        plan,origin,x=prepare(source,self.initial,self.model,self.limits,.03,collision,log=lambda _:None)
        for s in source:
            np.testing.assert_allclose(plan["spline"](s.t-origin),s.joints,atol=1e-7)
            self.assertAlmostEqual(x(s.t),s.world_x,places=9)
        self.assertLess(origin,0.)
        np.testing.assert_allclose(plan["positions"][0],self.initial,atol=1e-9)
        np.testing.assert_allclose(plan["velocities"][-1],0.,atol=1e-9)
        self.assertTrue(any(abs(c-.41)<1e-9 for c in checks))
        self.assertAlmostEqual(x(origin),x(origin+.001),places=9)
        self.assertGreater(len(checks),len(source))

    def test_bad_tcp_rejected(self):
        source=samples()
        source[10]=replace(source[10],pose=(.5,0.,0.,0.,0.,0.,1.))
        with self.assertRaisesRegex(PlanRejected,"TCP"):
            paint_plan(source,self.model,self.limits)

    def test_collision_rejected(self):
        with self.assertRaises(CollisionRejected):
            prepare(samples(),self.initial,self.model,self.limits,.03,lambda x,q:False,log=lambda _:None)

    def test_unreachable_fixed_time_rejected(self):
        with self.assertRaisesRegex(PlanRejected,"timing"):
            paint_plan(samples(),self.model,(np.full(7,.001),*self.limits[1:]))

    def test_zero_transfer_rejected(self):
        source=samples()+samples(1.,"2",.5)
        with self.assertRaisesRegex(PlanRejected,"intergroup"):
            prepare(source,self.initial,self.model,self.limits,.03,lambda x,q:True,log=lambda _:None)

    def test_direct_action_and_ui_dispatch(self):
        tree=ast.parse((ROOT/"openarmx-control/scripts/openarmx_at4_execute.py").read_text())
        run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="run")
        self.assertTrue(any(isinstance(n,ast.Attribute) and n.attr=="send_goal_async" for n in ast.walk(run)))
        self.assertFalse(any(isinstance(n,ast.Attribute) and n.attr in ("solve","compute_ik") for n in ast.walk(run)))
        ui=ast.parse((ROOT/"controlstation/control_station/pages/painting_work.py").read_text())
        dispatch=next(n for n in ast.walk(ui) if isinstance(n,ast.FunctionDef) and n.name=="_run_at4_replay")
        self.assertIn("openarmx_at4_execute.py",ast.unparse(dispatch))
        self.assertIn("--execute-fake-hardware",ast.unparse(dispatch))


if __name__=="__main__":
    unittest.main()
