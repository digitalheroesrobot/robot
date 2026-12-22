"""ROS-free tests of the AT4 direct simulation trajectory."""
import ast
from dataclasses import replace
from types import SimpleNamespace as NS
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"openarmx-control/scripts"))
from openarmx_at4_execute import (prepare,paint_plan,PlanRejected,CollisionRejected,
    direct_graph,verify_sibling_hardware,ACTION_TYPE,MANAGER_SERVICE_PREFIX,
    wait_for_direct_graph,GraphNotReady)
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


class SimulationGraphTests(unittest.TestCase):
    def graph(self, namespaces=("/", "/robot2", "/robot3")):
        nodes=[]; services=[]; actions=[]
        for ns in namespaces:
            ctrl=(ns[1:]+"_" if ns!="/" else "")+"left_joint_trajectory_controller"
            prefix=ns.rstrip("/")
            nodes.extend([("move_group",ns),("controller_manager",ns),(ctrl,ns)])
            for suffix,kind in (("list_controllers","ListControllers"),
                                ("list_hardware_components","ListHardwareComponents")):
                services.append(("controller_manager",ns,prefix+"/controller_manager/"+suffix,
                                 [MANAGER_SERVICE_PREFIX+kind]))
            actions.append((ctrl,ns,prefix+"/"+ctrl+"/follow_joint_trajectory",[ACTION_TYPE]))
        return nodes,services,actions,[("joint_state_broadcaster","/")]

    def test_normal_three_robot_launch(self):
        self.assertEqual(direct_graph(*self.graph()),("/robot2","/robot3"))

    def test_single_robot_launch(self):
        self.assertEqual(direct_graph(*self.graph(("/",))),())

    def test_duplicate_or_unknown_manager_blocked(self):
        for duplicate in (("controller_manager","/"),("controller_manager","/robot2"),
                          ("controller_manager","/unknown"),("move_group","/")):
            graph=self.graph()
            graph[0].append(duplicate)
            with self.subTest(duplicate=duplicate),self.assertRaises(PlanRejected):
                direct_graph(*graph)

    def test_cross_namespace_service_or_action_blocked(self):
        graph=self.graph()
        graph[1].append(("controller_manager","/robot2","/controller_manager/list_controllers",
                         [MANAGER_SERVICE_PREFIX+"ListControllers"]))
        with self.assertRaises(PlanRejected):
            direct_graph(*graph)
        graph=self.graph()
        graph[2].append(("robot2_left_joint_trajectory_controller","/robot2",
                         "/left_joint_trajectory_controller/follow_joint_trajectory",[ACTION_TYPE]))
        with self.assertRaises(PlanRejected):
            direct_graph(*graph)

    def test_missing_action_or_mixed_offline_blocked(self):
        graph=self.graph(); graph[2].pop()
        with self.assertRaises(PlanRejected): direct_graph(*graph)
        graph=self.graph(); graph[0].append(("robot1_reachability_joint_state_publisher","/"))
        with self.assertRaises(PlanRejected): direct_graph(*graph)

    def test_namespaced_feedback_cannot_feed_robot1(self):
        graph=self.graph(); graph[3].append(("joint_state_broadcaster","/robot2"))
        with self.assertRaises(PlanRejected): direct_graph(*graph)

    def test_dds_discovery_waits_for_complete_stable_graph(self):
        now=[0.]
        messages=[]
        full=self.graph()
        def inspect():
            if now[0]<.4:
                return direct_graph([],[],[],[])
            if now[0]<.8:
                return direct_graph(full[0],full[1][:-1],full[2],full[3])
            if now[0]<1.2:
                return direct_graph(full[0],full[1],full[2][:-1],full[3])
            return direct_graph(*full)
        result=wait_for_direct_graph(inspect,lambda:now.__setitem__(0,now[0]+.1),
            clock=lambda:now[0],timeout=4.,stable_time=.75,log=messages.append)
        self.assertEqual(result,("/robot2","/robot3"))
        self.assertGreaterEqual(now[0],1.95)
        self.assertIn("/move_group=0",messages[0])

    def test_missing_global_manager_times_out_with_counts(self):
        now=[0.]
        with self.assertRaisesRegex(PlanRejected,r"not ready.*?/move_group=1; /controller_manager=0"):
            wait_for_direct_graph(lambda:direct_graph([("move_group","/")],[],[],[]),
                lambda:now.__setitem__(0,now[0]+.1),clock=lambda:now[0],
                timeout=.3,log=lambda _:None)

    def test_duplicate_global_manager_never_retried(self):
        graph=self.graph()
        graph[0].append(("controller_manager","/"))
        with self.assertRaisesRegex(PlanRejected,r"duplicate.*?/controller_manager=2"):
            wait_for_direct_graph(lambda:direct_graph(*graph),
                lambda:self.fail("unsafe duplicate must not be retried"),log=lambda _:None)

    def test_missing_endpoints_are_transient_not_an_authorization(self):
        graph=self.graph(); graph[1].pop()
        with self.assertRaises(GraphNotReady):
            direct_graph(*graph)

    def test_sibling_fake_hardware_and_claims(self):
        interfaces=[f"openarmx_robot2_left_joint{i}/position" for i in range(1,8)]
        component=NS(class_type="fake_components/GenericSystem",state=NS(label="active"),
                     command_interfaces=[NS(name=i) for i in interfaces])
        controller=NS(name="robot2_left_joint_trajectory_controller",state="active",
                      type="joint_trajectory_controller/JointTrajectoryController",
                      claimed_interfaces=interfaces)
        broadcaster=NS(name="joint_state_broadcaster",state="active",claimed_interfaces=[])
        verify_sibling_hardware("/robot2",[component],[controller,broadcaster])
        component.class_type="openarmx_hardware/RealSystem"
        with self.assertRaisesRegex(PlanRejected,"unverified"):
            verify_sibling_hardware("/robot2",[component],[controller])
        component.class_type="fake_components/GenericSystem"
        component.command_interfaces.append(NS(name="openarmx_left_joint1/position"))
        with self.assertRaisesRegex(PlanRejected,"foreign"):
            verify_sibling_hardware("/robot2",[component],[controller])
        component.command_interfaces.pop()
        broadcaster.claimed_interfaces=[interfaces[0]]
        with self.assertRaisesRegex(PlanRejected,"claims"):
            verify_sibling_hardware("/robot2",[component],[controller,broadcaster])


if __name__=="__main__":
    unittest.main()
