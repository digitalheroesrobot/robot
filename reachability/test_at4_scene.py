"""AT4 fast-scene equivalence and fail-closed tests, without ROS or hardware."""
import copy
import sys
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from AT3_Scene import Session, MESH_ID, FRAME, pose_matrix
from AT4_Scene import (MovingScene, AnalysisBudget, BudgetExceeded,
                       background_fingerprint, move_message, _pose_message)
from AT4_Planner import transfer, sample_times, check_bounds
from scipy.interpolate import BPoly
import test_at4_planner as fixtures
import test_validated_painting as painting_tests


class Msg(types.SimpleNamespace):
    def get_fields_and_field_types(self):
        return dict.fromkeys(vars(self),"mock")


def pose(matrix=np.eye(4)):
    return _pose_message(matrix,Msg(position=Msg(x=0.,y=0.,z=0.),
        orientation=Msg(x=0.,y=0.,z=0.,w=1.)))


class CollisionObject(Msg):
    ADD=0
    MOVE=3
    def __init__(self):
        super().__init__(id="",header=Msg(frame_id=""),pose=pose(),meshes=[],
            mesh_poses=[],primitives=[],planes=[],subframe_names=[],operation=0)


class AT4SceneTests(unittest.TestCase):
    def test_background_matches_original_and_detects_mutations(self):
        scene=painting_tests.SceneFingerprintTests().fixture()
        self.assertEqual(background_fingerprint(scene),Session.fingerprint(scene))
        before=background_fingerprint(scene)
        scene.world.collision_objects[1].meshes[0].vertices[0].x=.01
        self.assertNotEqual(background_fingerprint(scene),before)
        # Original product is excluded from the background hash in both
        # implementations, but duplicate products and malformed metadata fail.
        scene.world.collision_objects.append(copy.deepcopy(scene.world.collision_objects[0]))
        with self.assertRaisesRegex(RuntimeError,"Duplicate product"):
            background_fingerprint(scene)

    def test_pose_only_move_preserves_nonidentity_mesh_local_pose(self):
        vertices=np.array([[0.,0.,0.],[.1,0.,0.],[0.,.1,0.],[0.,0.,.1]])
        faces=np.array([[0,1,2],[0,1,3],[0,2,3],[1,2,3]])
        previous=CollisionObject()
        previous.id=MESH_ID
        previous.header.frame_id=FRAME
        old=np.eye(4); old[:3,3]=[.41,.1,.3]
        local=np.eye(4); local[:3,:3]=Rotation.from_euler("z",.2).as_matrix()
        local[:3,3]=[.01,.02,.03]
        previous.pose=pose(old@np.linalg.inv(local))
        previous.mesh_poses=[pose(local)]
        previous.meshes=[Msg(vertices=[Msg(x=x,y=y,z=z) for x,y,z in vertices],
                            triangles=[Msg(vertex_indices=f.tolist()) for f in faces])]
        session=MovingScene.__new__(MovingScene)
        session.vertices,session.faces=vertices,faces
        session.identity_frames=(FRAME,)
        session.check_product(previous,old)
        target=old.copy();target[0,3]+=.015
        move=move_message(previous,old,target,CollisionObject)
        self.assertEqual(move.operation,CollisionObject.MOVE)
        self.assertFalse(move.meshes)
        self.assertFalse(move.mesh_poses)
        updated=copy.deepcopy(previous)
        updated.pose=move.pose
        session.check_product(updated,target)
        updated.meshes[0].vertices[1].x+=.002
        with self.assertRaisesRegex(RuntimeError,"geometry does not match"):
            session.check_product(updated,target)

    def test_place_retains_before_after_verification_and_avoids_add(self):
        session=MovingScene.__new__(MovingScene)
        session.target=np.eye(4);session.base=session.target.copy()
        session.original_product=None
        session.previous_target=None;session.dirty=False;session.moves=session.adds=0
        session.pose_move_supported=True
        previous=CollisionObject();previous.id=MESH_ID
        scene=Msg(world=Msg(collision_objects=[previous]))
        calls=[]
        session.verify_fake=lambda:calls.append("runtime")
        session.read=lambda:(calls.append("read") or scene)
        session.check_background=lambda _:calls.append("background")
        session.check_product=lambda *_:calls.append("product")
        session.verify=lambda:calls.append("verify")
        session.apply=lambda msg:calls.append(("apply",msg.operation,len(msg.meshes)))
        session.build=Mock(side_effect=AssertionError("mesh rebuilt"))
        target=np.eye(4); target[0,3]=.05
        msg=types.ModuleType("moveit_msgs.msg");msg.CollisionObject=CollisionObject
        with patch.dict(sys.modules,{"moveit_msgs.msg":msg}):
            session.place(target)
        self.assertEqual(calls,["runtime","read","background","product",("apply",3,0),"verify"])
        self.assertEqual((session.moves,session.adds),(1,0))
        np.testing.assert_array_equal(session.target,target)
        self.assertIsNone(session.previous_target)

    def test_move_rejection_rechecks_original_before_add_fallback(self):
        session=MovingScene.__new__(MovingScene)
        session.target=np.eye(4);session.base=session.target.copy()
        session.original_product=None;session.previous_target=None;session.dirty=False
        session.moves=session.adds=0;session.pose_move_supported=True
        previous=CollisionObject();previous.id=MESH_ID
        scene=Msg(world=Msg(collision_objects=[previous]))
        events=[]
        session.verify_fake=lambda:events.append("runtime")
        session.read=lambda:scene
        session.check_background=lambda _:events.append("background")
        session.check_product=lambda *_:events.append("product")
        session.verify=lambda:events.append("verify")
        session.build=lambda _:CollisionObject()
        def apply(msg):
            events.append(msg.operation)
            if msg.operation==CollisionObject.MOVE:
                raise RuntimeError("MoveIt rejected the product scene change")
        session.apply=apply
        target=np.eye(4);target[0,3]=.05
        msg=types.ModuleType("moveit_msgs.msg");msg.CollisionObject=CollisionObject
        with patch.dict(sys.modules,{"moveit_msgs.msg":msg}):
            session.place(target)
        self.assertEqual(events,["runtime","background","product",3,
                                 "runtime","background","product",0,"verify"])
        self.assertFalse(session.pose_move_supported)

    def test_parallel_model_reads_do_not_cache_live_response(self):
        session=MovingScene.__new__(MovingScene)
        session.runtime_mode="hardware_free"
        session.budget=AnalysisBudget()
        session.offline_models=["urdf"]*3
        session.graph_mode=lambda:"hardware_free"
        events=[]
        names=("move_group","robot1_reachability_joint_state_publisher",
               "robot1_reachability_robot_state_publisher")
        answers={name:"urdf" for name in names}
        def client(name):
            future=Msg(done=lambda:True,result=lambda:Msg(values=[Msg(type=4,string_value=answers[name])]))
            return Msg(srv_name=name,wait_for_service=lambda **_:True,
                       call_async=lambda req:(events.append("send "+name) or future))
        session.model_clients={n:client(n) for n in names}
        ros=types.ModuleType("rclpy")
        ros.spin_until_future_complete=lambda *_,**__:events.append("wait")
        ros.spin_once=lambda *_,**__:None
        session.node=None
        srv=types.ModuleType("rcl_interfaces.srv");srv.GetParameters=Msg(Request=Msg)
        msg=types.ModuleType("rcl_interfaces.msg");msg.ParameterType=Msg(PARAMETER_STRING=4)
        with patch.dict(sys.modules,{"rclpy":ros,"rcl_interfaces.srv":srv,"rcl_interfaces.msg":msg}):
            session.verify_fake()
            self.assertEqual(events[:3],["send "+name for name in names])
            answers[names[-1]]="changed model"
            with self.assertRaisesRegex(RuntimeError,"model changed"):
                session.verify_fake()

    def test_budget_expires_but_cleanup_is_not_cancelled(self):
        now=[0.]
        budget=AnalysisBudget(270.,lambda:now[0])
        self.assertEqual(budget.remaining(),270.)
        now[0]=270.
        with self.assertRaises(BudgetExceeded):budget.check()
        budget.cleanup=True
        self.assertEqual(budget.remaining(),float("inf"))
        budget.cleanup=False
        with self.assertRaises(BudgetExceeded):budget.check()

    def test_transfer_refinement_is_same_quintic_and_spacing_rules(self):
        fixture=fixtures.AT4Tests();fixture.setUp()
        q0=np.zeros(7);q1=np.ones(7)*.7
        z=np.zeros(7); duration=3.
        original=BPoly.from_derivatives([0.,duration],[[q0,z,z],[q1,z,z]])
        plan=transfer(fixture.model,fixture.limits,q0,z,z,q1,z,z,duration)
        dense=np.linspace(0.,duration,200)
        for k in range(3):
            np.testing.assert_allclose(plan["spline"](dense,k),original(dense,k),atol=1e-9)
        check_bounds(plan["spline"],fixture.model,fixture.limits)
        samples=sample_times(plan,.03)
        self.assertLessEqual(np.diff(samples).max(),.01+1e-10)
        self.assertLessEqual(np.abs(np.diff(plan["spline"](samples),axis=0)).max(),np.radians(.25)+1e-10)
        old=dict(times=original.x,positions=original(original.x),spline=original,duration=duration,paint=False)
        self.assertLess(len(samples),len(sample_times(old,.03)))


if __name__=="__main__":
    unittest.main()
