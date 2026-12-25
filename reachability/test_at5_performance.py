"""AT5 fast path equivalence tests, without ROS or hardware."""
import ast
import copy
import pickle
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace
import numpy as np
from scipy.interpolate import BPoly

from AT4_Planner import sample_times as original_samples
from AT5_Planner import sample_times, _plan
from AT5_Paint_Spline import PaintHermite
from AT5_Scene import at5_scene_class
from AT4_Scene import MovingScene, scoped_at4_scene_class, AnalysisBudget
from Robot2_ATX_Scene import Robot2Scene
from Robot3_ATX_Scene import Robot3Scene
from test_at4_scene_performance import Message, scene_for, V, F, pose

class PerformanceTests(unittest.TestCase):
    def test_fast_grid_matches_original_exactly(self):
        rng=np.random.default_rng(21)
        for count in (2,17,1802):
            t=np.r_[0.,np.cumsum(rng.uniform(.001,.008,count-1))]
            q=np.zeros((count,7));q[:,0]=.1*np.sin(t);q[:,2]=.03*np.cos(t)
            for spline in (PaintHermite.from_samples(t,q),BPoly.from_derivatives(t,np.stack((q,np.zeros_like(q),np.zeros_like(q)),axis=1))):
                for paint,speed,conveyor in ((True,.05,.03),(True,.35,.03),(False,0.,.2)):
                    with self.subTest(count=count,paint=paint,speed=speed):
                        plan=_plan(spline,paint,speed)
                        np.testing.assert_array_equal(original_samples(plan,conveyor),sample_times(plan,conveyor))

    def test_every_moving_sample_keeps_three_fresh_verified_reads(self):
        for base in (MovingScene,scoped_at4_scene_class(Robot2Scene),scoped_at4_scene_class(Robot3Scene)):
            cls=at5_scene_class(base);s=cls.__new__(cls)
            s.vertices=V.copy();s.faces=F.copy();s.identity_frames=(base.frame,)
            s.base=np.eye(4);s.target=None;s.dirty=False;s.previous_target=None
            s.moves=s.adds=0;s.pose_move_supported=True
            live=scene_for(base.frame)
            s.original_product=copy.deepcopy(live.world.collision_objects[0])
            s.verified_read=Mock(side_effect=lambda:copy.deepcopy(live))
            s.check_product=Mock(wraps=s.check_product)
            s.check_background=Mock()
            s.pose_move_message=Mock(side_effect=lambda prev,old,target,typ:Message(operation=2,pose=pose(target[:3,3])))
            def apply(msg):live.world.collision_objects[0].pose=copy.deepcopy(msg.pose)
            s.apply=Mock(side_effect=apply)
            target=s.base.copy();target[0,3]=.03
            with patch.dict(sys.modules,{"moveit_msgs.msg":Message(CollisionObject=Message(MOVE=2))}):
                s.place(target);s.verify()
                self.assertEqual(s.verified_read.call_count,3)
                self.assertEqual(s.check_product.call_count,3)
                self.assertEqual(s.check_background.call_count,3)
                self.assertEqual(s.apply.call_count,1)
                # Exact same pose: no additional move, but pre and
                # post-validity checks both remain fresh.
                s.place(target);s.verify()
                self.assertEqual(s.verified_read.call_count,5)
                self.assertEqual(s.apply.call_count,1)

    def test_byte_identical_geometry_cache_never_caches_pose_or_validity(self):
        cls=at5_scene_class(MovingScene);s=cls.__new__(cls)
        s.vertices=V.copy();s.faces=F.copy();s.identity_frames=(cls.frame,)
        obj=scene_for(cls.frame).world.collision_objects[0]
        with patch.dict(sys.modules,{"rclpy.serialization":Message(serialize_message=pickle.dumps)}):
            s.check_product(obj,np.eye(4));s.check_product(obj,np.eye(4))
            self.assertEqual(s.at5_mesh_hits,1)
            obj.pose.position.x=.03
            with self.assertRaisesRegex(RuntimeError,"geometry does not match"):
                s.check_product(obj,np.eye(4))
            target=np.eye(4);target[0,3]=.03
            s.check_product(obj,target)
            obj.meshes[0].vertices[0].x+=.001
            with self.assertRaisesRegex(RuntimeError,"geometry does not match"):
                s.check_product(obj,target)

    def test_read_only_calls_overlap_and_graph_failure_is_fatal(self):
        cls=at5_scene_class(MovingScene);s=cls.__new__(cls)
        s.budget=AnalysisBudget(float("inf"));s.node=Mock()
        future=Mock();future.done.return_value=True;future.result.return_value=Message(scene="fresh")
        s.get_client=Mock(srv_name="/get_planning_scene");s.get_client.wait_for_service.return_value=True
        s.get_client.call_async.return_value=future
        s.verify_fake=Mock(side_effect=lambda:s.get_client.call_async.assert_called_once())
        req=Mock(return_value=Message(components=Message(components=0)))
        components=Message(ROBOT_STATE=1,ROBOT_STATE_ATTACHED_OBJECTS=2,WORLD_OBJECT_GEOMETRY=4,
                           ALLOWED_COLLISION_MATRIX=8,TRANSFORMS=16,OCTOMAP=32,LINK_PADDING_AND_SCALING=64)
        with patch.dict(sys.modules,{"rclpy":Message(spin_until_future_complete=Mock()),
            "moveit_msgs.msg":Message(PlanningSceneComponents=components),
            "moveit_msgs.srv":Message(GetPlanningScene=Message(Request=req))}):
            self.assertEqual(s.verified_read(),"fresh")
            self.assertEqual(s.get_client.call_async.call_args.args[0].components.components,127)
            s.verify_fake.side_effect=RuntimeError("graph changed")
            with self.assertRaisesRegex(RuntimeError,"graph changed"):s.verified_read()

    def test_terminal_ui_changes_stop_to_close_and_activates_dialog(self):
        root=Path(__file__).resolve().parent
        path=root.parent/"openarmx-painting-robot/app/main_window.py"
        if not path.exists():path=root/"main_window.py"
        tree=ast.parse(path.read_text())
        method=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=="_set_at5_terminal_status")
        ns={};exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),"exec"),ns)
        fn=ns[method.name]
        for success in (True,False):
            s=SimpleNamespace(_at5_log_dialog=Mock(),_at5_state_label=Mock(),_at5_stop_button=Mock(),
                              _request_stop_interactive_trajectory_analysis=Mock(),status_bar=Mock(),_flush_reachability_log=Mock())
            self.assertIs(fn(s,success),s._at5_log_dialog)
            s._at5_stop_button.setText.assert_called_once_with("CLOSE LOG")
            s._at5_stop_button.clicked.disconnect.assert_called_once_with(s._request_stop_interactive_trajectory_analysis)
            s._at5_stop_button.clicked.connect.assert_called_once_with(s._at5_log_dialog.accept)
            self.assertIn("PASSED" if success else "FAILED",s._at5_state_label.setText.call_args.args[0])
            s._at5_log_dialog.activateWindow.assert_called_once()
        text=path.read_text()
        self.assertIn('QFileDialog.getSaveFileName(parent,"AT5 passed',text)
        self.assertIn('AT5 PASSED — NOT SAVED',text)
        self.assertIn('AT5 PASSED — CSV AND JOINT JSON SAVED',text)

if __name__=="__main__":unittest.main()
