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
    wait_for_direct_graph,GraphNotReady,cell_product_transform,matrix_from_pose,verify_product_in_frame,
    boundary_ramp,make_plan,bounds,leading_plan,stopping_plan)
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

    def test_joint6_near_limit_lead_in_old_taper_fails(self):
        self.limits[0][5]=20.943946
        q=np.zeros(7); v=q.copy(); a=q.copy()
        q[5]=1.9; v[5]=-2.; a[5]=20.
        # Reproduce the original single-polynomial search: every duration fails.
        for d in np.geomspace(.02,5.,45):
            d=np.ceil(d*1e9)/1e9
            with self.assertRaises(PlanRejected):
                bounds(make_plan([-d,0.],[q-.5*d*v+d*d*a/12,q],
                    [np.zeros(7),v],[np.zeros(7),a]),self.model,self.limits)
        p=boundary_ramp(q,v,a,self.model,self.limits,0.,lead=True)
        bounds(p,self.model,self.limits)
        np.testing.assert_allclose(p["positions"][-1],q,atol=1e-12)
        np.testing.assert_allclose(p["velocities"][-1],v,atol=1e-12)
        np.testing.assert_allclose(p["accelerations"][-1],a,atol=1e-12)
        np.testing.assert_allclose(p["velocities"][0],0.,atol=1e-12)
        np.testing.assert_allclose(p["accelerations"][0],0.,atol=1e-12)
        self.assertLess(p["duration"],.15)

    def test_independent_axis_ramps_and_time_reversal(self):
        q=np.zeros(7); v=np.array([.2,-.8,1.5,0.,.4,-2.,0.])
        a=np.array([2.,-5.,12.,-20.,0.,20.,0.])
        stop=boundary_ramp(q,v,a,self.model,self.limits,1.)
        lead=boundary_ramp(q,-v,a,self.model,self.limits,0.,lead=True)
        for p in (lead,stop):
            bounds(p,self.model,self.limits)
        self.assertGreater(len(stop["times"]),3)
        np.testing.assert_allclose(stop["positions"],lead["positions"][::-1],atol=1e-12)
        np.testing.assert_allclose(stop["velocities"],-lead["velocities"][::-1],atol=1e-12)
        np.testing.assert_allclose(stop["accelerations"],lead["accelerations"][::-1],atol=1e-12)
        self.assertAlmostEqual(stop["times"][0],1.)
        self.assertAlmostEqual(lead["times"][-1],0.)

    def test_impossible_outward_boundary_not_relaxed(self):
        q=np.zeros(7); v=q.copy(); a=q.copy()
        q[5]=self.model.upper[5]; v[5]=-1.
        with self.assertRaises(PlanRejected):
            boundary_ramp(q,v,a,self.model,self.limits,0.,lead=True)
        with self.assertRaises(PlanRejected):
            boundary_ramp(q,-v,a,self.model,self.limits,0.)

    def test_prepare_preserves_joint6_paint_samples_and_timing(self):
        self.limits[0][5]=20.943946
        source=[]
        for t in np.linspace(0.,.1,21):
            q=np.zeros(7); q[0]=.1+.01*t; q[5]=1.9-2*t+10*t*t
            source.append(Sample(float(t),.41+.03*t,(*q[:3],0.,0.,0.,1.),
                                 "1",tuple(q),170.))
        initial=np.zeros(7)
        checks=[]
        plan,origin,x=prepare(source,initial,self.model,self.limits,.03,
                            lambda px,q:checks.append((px,q.copy())) or True,log=lambda _:None)
        bounds(plan,self.model,self.limits)
        for s in source:
            np.testing.assert_allclose(plan["spline"](s.t-origin),s.joints,atol=1e-7)
            self.assertAlmostEqual(x(s.t),s.world_x,places=9)
        self.assertAlmostEqual(x(0.),.41)
        self.assertAlmostEqual(x(.1),.413)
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


class CollisionFrameTests(unittest.TestCase):
    def test_actual_controlstation_and_archived_at4_pose(self):
        # Reported Control Station XYZ/RPY and the corresponding validated AT4 transform.
        expected=np.array([[.2795964517353743,-.4958190619357362,-.8221856736760591,.53],
                           [-.9145187862775208,-.3982996258276243,-.07080111306374302,.65],
                           [-.2923717047227365,.7716999843765328,-.5647990088436594,.4],
                           [0.,0.,0.,1.]])
        actual=cell_product_transform(.41,.005,1.2,126.2,17.,107.)
        np.testing.assert_allclose(actual,expected,atol=1e-12)
        end=cell_product_transform(.5,.005,1.2,126.2,17.,107.)
        np.testing.assert_allclose(end[:3,3]-actual[:3,3],[-.09,0.,0.],atol=1e-12)
        np.testing.assert_allclose(end[:3,:3],actual[:3,:3],atol=1e-12)

    def fixture(self):
        from AT4_Scene import _pose_message
        from AT3_Scene import FRAME,MESH_ID
        def pose(matrix=np.eye(4)):
            return _pose_message(matrix,NS(position=NS(x=0.,y=0.,z=0.),
                                           orientation=NS(x=0.,y=0.,z=0.,w=1.)))
        class Object(NS):
            MOVE=3
            def __init__(self):
                super().__init__(id=MESH_ID,header=NS(frame_id=FRAME),pose=pose(),
                    meshes=[],mesh_poses=[],primitives=[],planes=[],subframe_names=[],operation=0)
        v=np.array([[0.,0.,0.],[.1,0.,0.],[0.,.1,0.],[0.,0.,.1]])
        f=np.array([[0,1,2],[0,1,3],[0,2,3],[1,2,3]])
        base=matrix_from_pose((.1,-.3,.5),(15.,-20.,100.))
        old=cell_product_transform(.41,.005,1.2,126.2,17.,107.)
        local=matrix_from_pose((.01,.02,.03),(10.,20.,30.))
        obj=Object(); obj.header.frame_id="world"
        obj.pose=pose(np.linalg.inv(base)@old@np.linalg.inv(local))
        obj.mesh_poses=[pose(local)]
        obj.meshes=[NS(vertices=[NS(x=x,y=y,z=z) for x,y,z in v],
                       triangles=[NS(vertex_indices=t.tolist()) for t in f])]
        frames={FRAME:np.eye(4),"world":base}
        def lookup(frame):
            if frame not in frames:
                raise PlanRejected("Unverified frame")
            return frames[frame]
        return obj,Object,v,f,old,base,lookup

    def test_world_frame_verifies_full_geometry_and_move(self):
        from AT3_Scene import check_product,FRAME
        from AT4_Scene import move_message
        obj,Object,v,f,old,base,lookup=self.fixture()
        verify_product_in_frame(obj,v,f,old,lookup,check_product)
        new=cell_product_transform(.5,.005,1.2,126.2,17.,107.)
        msg=move_message(obj,old,new,Object,previous_to_base=base)
        self.assertEqual(msg.header.frame_id,FRAME)
        self.assertEqual(msg.operation,Object.MOVE)
        self.assertFalse(msg.meshes)
        # MoveIt may return the new geometry in either its world or base frame.
        obj.header.frame_id=FRAME
        obj.pose=msg.pose
        verify_product_in_frame(obj,v,f,new,lookup,check_product)
        obj.meshes[0].vertices[1].x+=.001
        with self.assertRaisesRegex(RuntimeError,"geometry does not match"):
            verify_product_in_frame(obj,v,f,new,lookup,check_product)

    def test_wrong_transform_or_unknown_frame_remains_rejected(self):
        from AT3_Scene import check_product
        obj,_,v,f,old,base,lookup=self.fixture()
        with self.assertRaisesRegex(RuntimeError,"frame='world'"):
            verify_product_in_frame(obj,v,f,old,lambda _:np.eye(4),check_product)
        obj.header.frame_id="unknown"
        with self.assertRaisesRegex(RuntimeError,"Unverified frame"):
            verify_product_in_frame(obj,v,f,old,lookup,check_product)

    def test_wrong_shape_still_rejected(self):
        from AT3_Scene import check_product
        obj,_,v,f,old,_,lookup=self.fixture()
        obj.primitives=[NS()]
        with self.assertRaisesRegex(RuntimeError,"primitives=1"):
            verify_product_in_frame(obj,v,f,old,lookup,check_product)


if __name__=="__main__":
    unittest.main()
