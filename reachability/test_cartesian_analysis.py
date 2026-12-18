"""ROS-independent regression tests for the Analyse Trajectory backend."""
import math
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from Descartes_Search import roll_candidates, search_ladder, split_strokes


class LadderTests(unittest.TestCase):
    def test_roll_samples_are_unique_and_cover_full_range(self):
        rolls = roll_candidates(15, 180, 15)
        self.assertEqual(len(rolls), 24)
        self.assertEqual(len({r % 360 for r in rolls}), len(rolls))
        self.assertEqual(rolls[:2], [0.0, 15])

    def test_graph_retains_alternative_when_original_branch_dead_ends(self):
        def connect(parent, target, roll, first):
            if first:
                if roll == 0:
                    return (0.1,), "dead-end"
                if roll == 15:
                    return (0.7,), "alternative"
            elif parent.state == (0.7,) and roll == 15:
                return (0.8,), "connected"
            return None
        paths = search_ladder([1, 2], (0.0,), connect, lambda x: x, beam_width=2)
        self.assertEqual([n.payload for n in paths[0]], ["alternative", "connected"])

    def test_no_partial_path(self):
        def connect(parent, target, roll, first):
            return ((0.1,), "first") if first else None
        self.assertEqual(search_ladder([1, 2], (0.0,), connect, lambda x: x), [])

    def test_stroke_split_preserves_order_and_disconnected_strokes(self):
        targets = [types.SimpleNamespace(group_id=g, id=i)
                   for i,g in enumerate(["1", "1", "1", "2", "1"])]
        self.assertEqual([[t.id for t in x] for x in split_strokes(targets, [0,0,1,2,0])],
                         [[0,1],[2],[3],[4]])

    def test_budget_is_respected(self):
        calls = []
        def connect(*args):
            calls.append(args)
        self.assertEqual(search_ladder([1], (0.0,), connect, lambda x:x, max_candidates=3), [])
        self.assertEqual(len(calls), 3)

    def test_stop_propagates(self):
        def stop():
            raise InterruptedError
        with self.assertRaises(InterruptedError):
            search_ladder([1], (0.0,), lambda *args: None, lambda x:x, stop=stop)


# Stub the ROS transport to exercise actual request construction, completeness
# checks and group-level logic without pretending ROS or hardware is installed.
class Request:
    def __setattr__(self, name, value):
        # ROS generated float64 setters reject integer values, even 1 or 0.
        if name in ("max_velocity_scaling_factor", "max_acceleration_scaling_factor"):
            if type(value) is not float:
                raise AssertionError(f"The '{name}' field must be of type 'float'")
        super().__setattr__(name, value)

    def __init__(self):
        self.header = types.SimpleNamespace()
        self.revolute_jump_threshold = 0.0


class BackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import importlib.util
        legacy = types.ModuleType("Reachability_Search")
        legacy.SequentialPathBuilder = object
        legacy.LEFT_JOINTS = ["j1", "j2"]
        legacy.TCP_LINK = "tcp"
        legacy.GROUP_NAME = "left_arm"
        legacy.load_targets = legacy.parse_args = lambda *a: None
        legacy.pose_for = lambda t, xyz, q, frame: types.SimpleNamespace(pose=(xyz,q))
        legacy.quaternion_multiply = lambda a,b:a
        legacy.normalize_quaternion = lambda *q:q
        legacy.left_positions = lambda state: state.joints
        legacy.set_left_positions = lambda state,pos: types.SimpleNamespace(joints=pos,is_diff=False)
        legacy.state_joint_map = lambda s:dict(zip(legacy.LEFT_JOINTS,s.joints))
        srv = types.ModuleType("moveit_msgs.srv")
        srv.GetCartesianPath = types.SimpleNamespace(Request=Request)
        mods = {"rclpy":types.ModuleType("rclpy"), "moveit_msgs":types.ModuleType("moveit_msgs"),
                "moveit_msgs.srv":srv,"Reachability_Search":legacy}
        spec = importlib.util.spec_from_file_location("test_backend",Path(__file__).with_name("Cartesian_Analysis.py"))
        cls.module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,mods):
            spec.loader.exec_module(cls.module)

    def make_node(self, fraction=1.0, point=(0.1,0.1)):
        node = self.module.CartesianAnalysis.__new__(self.module.CartesianAnalysis)
        node.args = types.SimpleNamespace(frame="base", velocity_scaling=0.1,
                     acceleration_scaling=0.1, plan_timeout=10, stop_file="")
        node.cartesian = object()
        node.get_clock=lambda:types.SimpleNamespace(now=lambda:types.SimpleNamespace(to_msg=lambda:None))
        jt = types.SimpleNamespace(joint_names=["j1","j2"],
                                   points=[types.SimpleNamespace(positions=point)])
        trajectory = types.SimpleNamespace(joint_trajectory=jt)
        node.call = lambda client, req, timeout: (
            setattr(node,"request",req) or types.SimpleNamespace(
                error_code=types.SimpleNamespace(val=1), fraction=fraction, solution=trajectory))
        return node

    def test_cartesian_request_and_actual_end_state(self):
        node = self.make_node()
        start = types.SimpleNamespace(joints=[0.,0.],is_diff=False)
        end,_ = node.cartesian_path(start, [("t1",(0,0,0),(0,0,0,1)),("t2",(1,0,0),(0,0,0,1))])
        self.assertTrue(node.request.avoid_collisions)
        self.assertEqual(len(node.request.waypoints),2)
        self.assertEqual(node.request.group_name,"left_arm")
        self.assertEqual(node.request.link_name,"tcp")
        self.assertEqual(end.joints,[0.1,0.1])

    def test_replay_resolution_is_stricter_without_changing_static_fast_path(self):
        node=self.make_node()
        start=types.SimpleNamespace(joints=[0.,0.],is_diff=False)
        poses=[("t",(0,0,0),(0,0,0,1))]
        self.assertIsNotNone(node.cartesian_path(start,poses,max_step=.001))
        self.assertEqual(node.request.max_step,.001)
        self.assertTrue(node.request.avoid_collisions)
        self.assertIsNotNone(node.cartesian_path(start,poses))
        self.assertEqual(node.request.max_step,.005)

    def replay_fixture(self,duration=.1,fraction=1.,point=(.1,.1)):
        import numpy as np
        node=self.make_node(fraction=fraction,point=point)
        original=node.call
        def call(*a,**k):
            result=original(*a,**k)
            result.solution.joint_trajectory.points[0].time_from_start=types.SimpleNamespace(
                sec=int(duration),nanosec=int((duration-int(duration))*1e9))
            return result
        node.call=call
        node.conveyor_settings=(.15,.005)
        node.state_valid=lambda state:(True,None)
        node.replay_pose_approach=lambda start,pose,recovery=False:(types.SimpleNamespace(joints=[.1,.1]),[])
        node.validate_selected=lambda segments:True
        model=types.SimpleNamespace(lower=np.array([-1.,-1.]),upper=np.array([1.,1.]),
                                    fk=lambda q:(np.array([9.,0.,0.]),np.eye(3),None,None))
        target=self.make_stroke()[:2]
        candidate=types.SimpleNamespace(group_id="1",world_x_m=[.94,.946],start_s=1.,
            times_s=[1.,1.2],joints=[[.1,.1],[.1,.1]],targets=target)
        state=types.SimpleNamespace(joints=[0.,0.],is_diff=False)
        return node, model, candidate, state

    def test_current_scene_requires_real_product_mesh_at_matching_pose(self):
        import numpy as np
        cls=self.module.CartesianAnalysis
        position=types.SimpleNamespace(x=.1,y=.2,z=.3)
        rotation=types.SimpleNamespace(x=0.,y=0.,z=0.,w=1.)
        obj=types.SimpleNamespace(id="pump_collision",meshes=[object()],
            header=types.SimpleNamespace(frame_id="base"),
            mesh_poses=[types.SimpleNamespace(position=position,orientation=rotation)])
        scene=types.SimpleNamespace(world=types.SimpleNamespace(collision_objects=[obj]))
        expected=np.eye(4);expected[:3,3]=[.1,.2,.3]
        np.testing.assert_allclose(cls.replay_product_pose(scene,expected,"base"),expected)
        position.x+=.005
        with self.assertRaisesRegex(ValueError,"POSE_MISMATCH"):
            cls.replay_product_pose(scene,expected,"base")
        scene.world.collision_objects=[]
        with self.assertRaisesRegex(ValueError,"NOT_REGISTERED"):
            cls.replay_product_pose(scene,expected,"base")

    def test_scene_frame_chain_resolves_rotation_and_translation(self):
        import numpy as np
        from scipy.spatial.transform import Rotation
        ns=types.SimpleNamespace
        def vec(v): return ns(x=v[0],y=v[1],z=v[2])
        def quat(q): return ns(x=q[0],y=q[1],z=q[2],w=q[3])
        r=Rotation.from_euler("z",90,degrees=True)
        obj=ns(id="pump_collision",meshes=[object()],header=ns(frame_id="world"),
               mesh_poses=[ns(position=vec([1.,0.,0.]),orientation=quat([0.,0.,0.,1.]))])
        def tf(parent,child,p,q):
            return ns(header=ns(frame_id=parent),child_frame_id=child,
                      transform=ns(translation=vec(p),rotation=quat(q)))
        scene=ns(world=ns(collision_objects=[obj]),fixed_frame_transforms=[
            tf("base","intermediate",[.1,.2,.3],r.as_quat()),
            tf("world","intermediate",[-.2,0.,0.],[0.,0.,0.,1.])])
        expected=np.eye(4);expected[:3,:3]=r.as_matrix();expected[:3,3]=[.1,1.4,.3]
        np.testing.assert_allclose(self.module.CartesianAnalysis.replay_product_pose(scene,expected,"base"),expected,atol=1e-12)
        scene.fixed_frame_transforms=[]
        with self.assertRaisesRegex(ValueError,"FRAME_MISMATCH"):
            self.module.CartesianAnalysis.replay_product_pose(scene,expected,"base")

    def test_replay_uses_pose_approach_and_skips_satisfied_leading_pose(self):
        import numpy as np
        node,model,candidate,state=self.replay_fixture()
        called=[]
        def approach(start,pose,recovery=False):
            called.append(pose)
            return types.SimpleNamespace(joints=[.1,.1]),[]
        node.replay_pose_approach=approach
        node.approach_goal=lambda *a: self.fail("Hidden joint goal is not controller behavior")
        model.fk=lambda q:(np.array([0.,0.,.5]),np.eye(3),None,None)
        result=node.conveyor_replay_preflight(state,model,candidate,[0.,0.],0.)
        self.assertTrue(result["passed"])
        self.assertEqual(len(called),1)
        self.assertEqual(result["already_satisfied_leading_poses"],1)
        self.assertEqual(len(node.request.waypoints),1)
        self.assertEqual(len(candidate.targets),2)

    def test_static_replay_requires_complete_cartesian_fraction(self):
        node,model,candidate,state=self.replay_fixture(fraction=.2083)
        result=node.conveyor_replay_preflight(state,model,candidate,[0.,0.],0.)
        self.assertFalse(result["passed"])
        self.assertEqual(result["reason"],"REPLAY_CARTESIAN_INCOMPLETE")
        self.assertIn("0.208300",result["cartesian_detail"])

    def test_static_replay_rejects_duration_beyond_conveyor_window(self):
        node,model,candidate,state=self.replay_fixture(duration=.3)
        result=node.conveyor_replay_preflight(state,model,candidate,[0.,0.],0.)
        self.assertFalse(result["passed"])
        self.assertEqual(result["reason"],"REPLAY_PAINT_EXCEEDS_WINDOW")

    def test_static_replay_rejects_near_limit_even_with_complete_fraction(self):
        node,model,candidate,state=self.replay_fixture(point=(.999,.1))
        # Make the approach end close enough to avoid the jump guard.
        candidate.joints[0]=[.99,.1]
        node.replay_pose_approach=lambda *a,**k:(types.SimpleNamespace(joints=[.99,.1]),[])
        result=node.conveyor_replay_preflight(state,model,candidate,[0.,0.],0.)
        self.assertFalse(result["passed"])
        self.assertEqual(result["reason"],"REPLAY_JOINT_LIMIT_RESERVE")
        self.assertEqual(result["limiting_joint"],"j1")
        self.assertEqual(result["limiting_joint_sample"],1)
        self.assertAlmostEqual(result["moveit_paint_s"],.1)

    def test_static_replay_success_only_claims_current_scene(self):
        node,model,candidate,state=self.replay_fixture()
        result=node.conveyor_replay_preflight(state,model,candidate,[0.,0.],0.)
        self.assertTrue(result["passed"])
        self.assertTrue(result["static_scene_only"])
        self.assertEqual(result["reason"],"STATIC_REPLAY_PREFLIGHT_PASSED")

    def test_cartesian_scaling_fields_accept_integer_cli_defaults(self):
        node = self.make_node()
        node.args.velocity_scaling = 1
        node.args.acceleration_scaling = 1
        start = types.SimpleNamespace(joints=[0.,0.],is_diff=False)
        result = node.cartesian_path(start, [("t",(0,0,0),(0,0,0,1))])
        self.assertIsNotNone(result)
        self.assertIs(type(node.request.max_velocity_scaling_factor), float)
        self.assertIs(type(node.request.max_acceleration_scaling_factor), float)
        self.assertEqual(node.request.max_velocity_scaling_factor, 1.0)
        self.assertEqual(node.request.max_acceleration_scaling_factor, 1.0)

    def test_partial_path_rejected(self):
        node = self.make_node(fraction=.99)
        node.analysis_failures = {}
        self.assertIsNone(node.cartesian_path(types.SimpleNamespace(joints=[0.,0.]), []))
        self.assertIn("fraction=0.990000", node.last_cartesian_detail)
        self.assertEqual(node.analysis_failures["PARTIAL_CARTESIAN"], 1)

    def test_joint_jump_rejected(self):
        node = self.make_node(point=(math.pi,0.))
        self.assertIsNone(node.cartesian_path(types.SimpleNamespace(joints=[0.,0.]), []))
        self.assertIn("OUTPUT_SAMPLE_JUMP", node.last_cartesian_detail)
        self.assertIn("joint=j1", node.last_cartesian_detail)

    def make_stroke(self):
        # 89 synthetic waypoints match the size, not the geometry, of the
        # reported run. No claims about the actual robot are made.
        return [types.SimpleNamespace(row_index=i+1, group_id="1",
                    x=i*.005, y=0., z=.5, qx=0., qy=0., qz=0., qw=1.)
                for i in range(89)]

    def test_coherent_roll_fallback_uses_whole_stroke(self):
        node = self.make_node()
        node.args.orientation_limit_deg = 180.
        node.args.orientation_step_deg = 15.
        node.args.max_candidates = 80
        attempts = []
        def plan(start, targets, rolls, start_goal=None):
            attempts.append((len(targets), list(rolls)))
            return ("end", [], rolls) if rolls[0] == 90. else None
        node.plan_full_stroke = plan
        stroke = self.make_stroke()
        self.assertIsNone(node.fast_stroke("start", stroke))
        self.assertEqual(node.constant_roll_stroke("start", stroke)[2], [90.] * 89)
        self.assertEqual(len(attempts), 4)
        self.assertTrue(all(n == 89 and len(set(rolls)) == 1 for n,rolls in attempts))

    def test_ladder_uses_ik_screening_and_only_complete_cartesian_hypotheses(self):
        node = self.make_node()
        node.args.orientation_limit_deg = 180.
        node.args.orientation_step_deg = 15.
        node.args.max_candidates = 80
        node.get_logger = lambda: types.SimpleNamespace(info=lambda msg: None)
        calls = {"ik": 0, "cartesian": 0}
        def ik(seed, target, xyz, q):
            calls["ik"] += 1
            return types.SimpleNamespace(joints=[target.x,0.])
        def plan(start, targets, rolls, start_goal=None):
            calls["cartesian"] += 1
            self.assertEqual(len(targets), 89)
            self.assertEqual(len(rolls), 89)
            self.assertIsNotNone(start_goal)
            # All full-path trials are rejected: IK success alone cannot pass.
            return None
        node.ik_goal = ik
        node.plan_full_stroke = plan
        self.assertIsNone(node.graph_stroke(types.SimpleNamespace(joints=[0.,0.]), self.make_stroke()))
        self.assertGreater(calls["ik"], 89)
        self.assertGreater(calls["cartesian"], 0)
        self.assertLessEqual(calls["cartesian"], node.MAX_GRAPH_FINALISTS)

    def test_axial_candidate_uses_selected_seed_and_needs_validation(self):
        node = self.make_node()
        node.args.max_candidates = 80
        node.args.orientation_limit_deg = 180.
        node.get_logger = lambda:types.SimpleNamespace(info=lambda msg:None)
        node.state_valid = lambda state:(True,None)
        target = self.make_stroke()[:2]
        path = [([.1,.2],-10.,.000001,0.),([.11,.21],-12.,.000001,0.)]
        node.axial_model = types.SimpleNamespace(candidates=lambda *a,**k:[path])
        checked = []
        def plan(start,targets,rolls,start_goal=None):
            checked.append((rolls,start_goal.joints))
            return None
        node.plan_full_stroke = plan
        node.sampled_axial_stroke = lambda *a:None
        self.assertIsNone(node.axial_stroke(types.SimpleNamespace(joints=[0.,0.]),target))
        self.assertEqual(checked,[([-10.,-12.],[.1,.2])])
        node.sampled_axial_stroke = lambda *a:("end",[],[-10.,-12.],"AXIAL_GRAPH_SAMPLED_COMPLETE")
        self.assertEqual(node.axial_stroke(types.SimpleNamespace(joints=[0.,0.]),target)[3],
                         "AXIAL_GRAPH_SAMPLED_COMPLETE")

    def test_sampled_axial_rejects_collision_before_approach(self):
        node=self.make_node()
        node.get_logger=lambda:types.SimpleNamespace(info=lambda msg:None)
        node.axial_model=types.SimpleNamespace(checked_samples=lambda *a,**k:[(0,0.,[.1,.2])])
        node.state_valid=lambda state:(False,None)
        node.approach_goal=lambda *a:self.fail("collision must reject before approach")
        start=types.SimpleNamespace(joints=[0.,0.])
        self.assertIsNone(node.sampled_axial_stroke(start,self.make_stroke()[:1],[]))
        self.assertEqual(node.last_failure_reason,"AXIAL_GRAPH_COLLISION")

    def test_ros_ik_ladder_budget_fails_closed(self):
        node=self.make_node()
        node.args.orientation_limit_deg=180.
        node.args.orientation_step_deg=15.
        node.args.max_candidates=80
        node.get_logger=lambda:types.SimpleNamespace(info=lambda msg:None)
        node.ROS_LADDER_TIME_BUDGET_S=0.
        node.ik_goal=lambda *a:self.fail("budget exhausted")
        self.assertIsNone(node.graph_stroke(types.SimpleNamespace(joints=[0.,0.]),self.make_stroke()))
        self.assertEqual(node.last_failure_reason,"IK_LADDER_BUDGET_EXCEEDED")

    def test_standoff_record_preserves_original_and_marks_corrected(self):
        node=self.make_node()
        t=self.make_stroke()[0]
        t.t="0.00"
        shifted=types.SimpleNamespace(**vars(t))
        shifted.z+=.03
        node.append_trajectory=lambda *a:None
        node.get_logger=lambda:types.SimpleNamespace(info=lambda msg:None)
        node.report_rows=[];node.reachability_rows=[];node.selected_points=[];node.processed_indices=set()
        method="STANDOFF_AXIAL_IK_CARTESIAN_COMPLETE"
        node.record_stroke([t],("end",[],[0.],method,[shifted]),method)
        row=node.report_rows[0]
        self.assertAlmostEqual(row["original_z"],t.z)
        self.assertAlmostEqual(row["selected_z"],shifted.z)
        self.assertIn("standoff_advance_30.000mm",row["candidate"])
        self.assertEqual(node.reachability_rows[0]["candidate_id"],2)

    def test_world_x_recommendation_never_accepts_or_moves_failed_stroke(self):
        from World_X_Search import WorldXCandidate
        node=self.make_node()
        node.current_state=lambda:"start"
        node.get_logger=lambda:types.SimpleNamespace(info=lambda msg:None)
        node.save_checkpoint=lambda:None
        node.make_markers=lambda *a:None
        node.fast_stroke=node.constant_roll_stroke=node.axial_stroke=node.standoff_stroke=node.graph_stroke=lambda *a:None
        node.recommend_world_x=lambda *a:WorldXCandidate(-.05,.54,0.)
        recorded=[]
        node.record_stroke=lambda targets,result,method:recorded.append((result,method))
        self.assertFalse(node.run_strokes([self.make_stroke()]))
        self.assertEqual(recorded,[(None,"WORLD_X_CANDIDATE_ONLY_540.000mm")])

    def test_fast_path_does_not_search_world_x(self):
        node=self.make_node()
        node.current_state=lambda:"start"
        node.get_logger=lambda:types.SimpleNamespace(info=lambda msg:None)
        node.save_checkpoint=lambda:None
        node.make_markers=lambda *a:None
        node.fast_stroke=lambda *a:("end",[],[])
        node.recommend_world_x=lambda *a:self.fail("fast path must remain first")
        node.record_stroke=lambda *a:None
        self.assertTrue(node.run_strokes([self.make_stroke()]))

    def test_conveyor_mode_preserves_static_fast_path_and_uses_original_state(self):
        node=self.make_node()
        node.current_state=lambda:"initial"
        node.get_logger=lambda:types.SimpleNamespace(info=lambda msg:None)
        node.save_checkpoint=lambda:None
        node.make_markers=lambda *a:None
        node.fast_stroke=lambda *a:("end",[],[])
        node.record_stroke=lambda *a:None
        node.recommend_world_x=lambda *a:self.fail("static fast path regression")
        node.conveyor_settings=(.15,.005)
        calls=[]
        node.conveyor_preview=lambda strokes,state:calls.append((strokes,state))
        strokes=[self.make_stroke()]
        self.assertTrue(node.run_strokes(strokes))
        self.assertEqual(calls,[(strokes,"initial")])

    def test_full_path_needs_final_collision_validation(self):
        node = self.make_node()
        node.get_logger = lambda: types.SimpleNamespace(info=lambda msg: None)
        node.approach = lambda *args: ("approached", [])
        node.cartesian_path = lambda *args: ("end", "trajectory")
        node.last_cartesian_detail = "COMPLETE"
        node.validate_selected = lambda segments: False
        self.assertIsNone(node.plan_full_stroke("start", self.make_stroke(), [0.] * 89))


if __name__ == "__main__":
    unittest.main()
