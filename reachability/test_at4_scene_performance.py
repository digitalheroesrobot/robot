"""AT4-only scene optimization equivalence tests; no ROS or execution."""
import copy
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from AT3_Scene import Session, MESH_ID
from AT4_Scene import (AnalysisBudget, MovingScene, background_fingerprint,
                       scoped_at4_scene_class)
from Robot2_ATX_Scene import Robot2Scene
from Robot3_ATX_Scene import Robot3Scene
from test_atx_scene_sync import V, F


class Message(SimpleNamespace):
    """Minimal mock of the ROS field schema (no mocked fingerprint logic)."""
    def get_fields_and_field_types(self):
        return dict.fromkeys(self.__dict__, "field")


def pose(xyz=(0.,0.,0.)):
    return Message(position=Message(x=xyz[0],y=xyz[1],z=xyz[2]),
                   orientation=Message(x=0.,y=0.,z=0.,w=1.))


def mesh_object(frame,vertices=V,faces=F):
    return Message(id=MESH_ID,header=Message(frame_id=frame,stamp=0),
                   pose=pose(),mesh_poses=[pose()],subframe_names=[],
                   meshes=[Message(vertices=[Message(x=float(x),y=float(y),z=float(z)) for x,y,z in vertices],
                           triangles=[Message(vertex_indices=[int(i) for i in f]) for f in faces])],
                   primitives=[],planes=[],operation=0)


def scene_for(frame,vertices=V,faces=F):
    return Message(
        world=Message(collision_objects=[mesh_object(frame,vertices,faces)],octomap=Message(data=[])),
        allowed_collision_matrix=Message(entry_names=["link",MESH_ID],
          entry_values=[Message(enabled=[False,False]),Message(enabled=[False,False])],
          default_entry_names=[],default_entry_values=[]),
        fixed_frame_transforms=[],link_padding=[],link_scale=[],
        robot_state=Message(attached_collision_objects=[],
          joint_state=Message(name=["other"],position=[0.]),
          multi_dof_joint_state=Message(joint_names=[],transforms=[],twist=[],wrench=[])))


class ScenePerformanceTests(unittest.TestCase):
    def test_background_fingerprints_match_original_for_each_robot(self):
        for base in (Robot2Scene,Robot3Scene):
            cls=scoped_at4_scene_class(base)
            self.assertIs(cls.place,MovingScene.place)
            self.assertIs(cls.verify,Session.verify)
            self.assertIs(cls.check_product,Session.check_product)
            self.assertIs(cls.fingerprint,background_fingerprint)
            self.assertIs(base.fingerprint,Session.fingerprint)  # ATX/AT2/AT3 unchanged
            scene=scene_for(base.frame)
            other=mesh_object(base.frame);other.id="other_collision"
            scene.world.collision_objects.append(other)
            expected=base.fingerprint(scene)
            self.assertEqual(cls.fingerprint(scene),expected)
            scene.world.collision_objects[0].pose.position.x=.03
            self.assertEqual(cls.fingerprint(scene),base.fingerprint(scene))
            self.assertEqual(cls.fingerprint(scene),expected)
            scene.world.collision_objects[1].pose.position.y=.001
            self.assertEqual(cls.fingerprint(scene),base.fingerprint(scene))
            self.assertNotEqual(cls.fingerprint(scene),expected)

    def test_every_live_product_and_background_read_still_verified(self):
        for base in (Robot2Scene,Robot3Scene):
            cls=scoped_at4_scene_class(base)
            s=cls.__new__(cls)
            s.vertices=V.copy();s.faces=F.copy()
            s.identity_frames=(base.frame,);s.target=np.eye(4)
            s.arm=np.zeros(7)
            live=scene_for(base.frame)
            live.robot_state.joint_state=Message(name=list(base.joints),position=[0.]*7)
            s.background=s.fingerprint(live)
            s.verify_fake=Mock()
            s.read=Mock(return_value=live)
            s.verify()
            s.read.assert_called_once()
            # Pose, geometry, connectivity, nonfinite and unrelated state
            # changes must still be rejected, not hidden by the fast hash.
            good=copy.deepcopy(live)
            for mutate in (
                lambda o: setattr(o.pose.position,"x",.001),
                lambda o: setattr(o.meshes[0].vertices[0],"z",.001),
                lambda o: setattr(o.meshes[0].vertices[0],"z",float("nan")),
                lambda o: setattr(o.meshes[0].triangles[0],"vertex_indices",[1,2,3]),
                lambda o: setattr(o.header,"frame_id","unexpected")):
                live=copy.deepcopy(good)
                mutate(live.world.collision_objects[0])
                s.read.return_value=live
                with self.assertRaises(RuntimeError):
                    s.verify()
            live=copy.deepcopy(good)
            live.robot_state.joint_state.position[0]=.001
            s.read.return_value=live
            with self.assertRaises(RuntimeError):
                s.verify()
            live=copy.deepcopy(good)
            live.allowed_collision_matrix.entry_values[1].enabled[0]=True
            s.read.return_value=live
            with self.assertRaisesRegex(RuntimeError,"exemptions"):
                s.verify()

    def test_each_sample_keeps_pre_move_post_move_and_post_validity_read(self):
        for base in (Robot2Scene,Robot3Scene):
            cls=scoped_at4_scene_class(base)
            s=cls.__new__(cls)
            s.vertices=V.copy();s.faces=F.copy();s.identity_frames=(base.frame,)
            s.base=np.eye(4);s.target=None;s.dirty=False;s.previous_target=None
            s.moves=s.adds=0;s.pose_move_supported=True
            live=scene_for(base.frame)
            live.robot_state.joint_state=Message(name=list(base.joints),position=[0.]*7)
            s.arm=np.zeros(7);s.original_product=copy.deepcopy(live.world.collision_objects[0])
            s.background=s.fingerprint(live)
            s.verify_fake=Mock()
            s.read=Mock(side_effect=lambda:copy.deepcopy(live))
            s.check_product=Mock(wraps=s.check_product)
            s.check_background=Mock(wraps=s.check_background)
            s.pose_move_message=Mock(side_effect=lambda previous,old,target,typ:
                                     Message(operation=2,pose=pose(target[:3,3])))
            def apply(msg):
                live.world.collision_objects[0].pose=copy.deepcopy(msg.pose)
            s.apply=Mock(side_effect=apply)
            target=s.base.copy();target[0,3]=.03
            with patch.dict(sys.modules,{"moveit_msgs.msg":Message(CollisionObject=Message(MOVE=2))}):
                s.place(target)
                # Same sequence as AT4_Simulation.collision_at_x, where the
                # independent state-validity request is between these calls.
                s.verify()
            self.assertEqual(s.read.call_count,3)
            self.assertEqual(s.verify_fake.call_count,3)
            self.assertEqual(s.check_product.call_count,3)
            self.assertEqual(s.check_background.call_count,3)
            self.assertEqual(s.apply.call_count,1)
            self.assertIsNone(s.previous_target)
            self.assertEqual(s.moves,1)

    def test_product_metadata_and_duplicates_remain_fail_closed(self):
        for base in (Robot2Scene,Robot3Scene):
            cls=scoped_at4_scene_class(base)
            live=scene_for(base.frame)
            live.world.collision_objects[0].pose.orientation.w=float("nan")
            with self.assertRaises((RuntimeError,ValueError)):
                cls.fingerprint(live)
            live=scene_for(base.frame)
            live.world.collision_objects.append(copy.deepcopy(live.world.collision_objects[0]))
            with self.assertRaisesRegex(RuntimeError,"Duplicate product"):
                cls.fingerprint(live)

    def test_full_startup_verification_is_not_replaced(self):
        for base in (Robot2Scene,Robot3Scene):
            cls=scoped_at4_scene_class(base)
            s=cls.__new__(cls);s.runtime_mode=None
            with patch.object(base,"verify_fake",autospec=True) as full:
                s.verify_fake()
                full.assert_called_once_with(s)

    def make_live_model_session(self,base):
        cls=scoped_at4_scene_class(base)
        s=cls.__new__(cls)
        s.runtime_mode="hardware_free";s.budget=AnalysisBudget(float("inf"))
        s.node=Mock();s.discover_graph_mode=Mock(return_value="hardware_free")
        s.offline_models=["verified original"]*3;s.identity_frames=frozenset([base.frame])
        names=("move_group",*base.publishers)
        events=[];clients={}
        for name in names:
            client=Mock(srv_name=name)
            future=Mock()
            future.done.return_value=True
            future.result.return_value=Message(values=[Message(type=4,string_value="verified original")])
            def dispatch(req,n=name,f=future):
                self.assertEqual(req.names,["robot_description"])
                events.append(n)
                return f
            client.call_async.side_effect=dispatch
            clients[name]=(client,future)
        s.model_clients={name:client for name,(client,_) in clients.items()}
        def spin(*args,**kwargs):
            # Every fresh request was dispatched before awaiting any response.
            self.assertEqual(events[-3:],list(names))
        modules={"rclpy":Message(spin_until_future_complete=spin),
                 "rcl_interfaces.srv":Message(GetParameters=Message(Request=Message)),
                 "rcl_interfaces.msg":Message(ParameterType=Message(PARAMETER_STRING=4))}
        return s,clients,events,modules

    def test_fresh_batched_models_and_both_graph_scans_every_time(self):
        for base in (Robot2Scene,Robot3Scene):
            s,clients,events,modules=self.make_live_model_session(base)
            with patch.dict(sys.modules,modules),patch.object(base,"model_check",side_effect=AssertionError("redundant parse")):
                s.verify_fake()
                s.verify_fake()
                self.assertEqual(len(events),6)
                for client,_ in clients.values():
                    self.assertEqual(client.call_async.call_count,2)
                self.assertEqual(s.discover_graph_mode.call_count,4)
                self.assertEqual(s.discover_graph_mode.call_args.kwargs,{"allow_missing":False})
                # Re-read changed model: no cached validity or stale response.
                clients[base.publishers[0]][1].result.return_value.values[0].string_value="changed"
                with self.assertRaisesRegex(RuntimeError,"model changed"):
                    s.verify_fake()

    def test_batched_model_failures_and_graph_changes_block_validation(self):
        for base in (Robot2Scene,Robot3Scene):
            s,clients,events,modules=self.make_live_model_session(base)
            with patch.dict(sys.modules,modules):
                s.discover_graph_mode.side_effect=["hardware_free",None]
                with self.assertRaisesRegex(RuntimeError,"graph changed"):
                    s.verify_fake()
                s.discover_graph_mode.side_effect=None
                first=clients["move_group"][1]
                first.done.return_value=False
                with self.assertRaisesRegex(RuntimeError,"Service timeout"):
                    s.verify_fake()
                first.done.return_value=True
                first.result.return_value.values[0].type=0
                with self.assertRaisesRegex(RuntimeError,"cannot verify"):
                    s.verify_fake()
                clients["move_group"][0].wait_for_service.return_value=False
                with self.assertRaisesRegex(RuntimeError,"Service unavailable"):
                    s.verify_fake()


if __name__=="__main__":
    unittest.main()
