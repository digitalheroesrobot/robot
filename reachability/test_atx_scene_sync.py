"""Offline regression for ATX collision-scene pose mismatch recovery."""
import copy
import sys
import unittest
from types import SimpleNamespace as M
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from AT3_Scene import FRAME, MESH_ID, Session, StationaryAnalysisScene, check_product
from AT4_Scene import AnalysisBudget
from ATX_Pose_Feasibility import _fast_scene_class, _legacy_scene_class


V=np.array([[0.,0.,0.],[.13,0.,0.],[0.,.08,0.],[0.,0.,.045]])
F=np.array([[0,1,2],[0,1,3],[0,2,3],[1,2,3]])


def pose(xyz=(0.,0.,0.)):
    return M(position=M(x=xyz[0],y=xyz[1],z=xyz[2]),
             orientation=M(x=0.,y=0.,z=0.,w=1.))


class Obj:
    ADD=0; REMOVE=1; MOVE=2
    def __init__(self):
        self.header=M(frame_id=FRAME); self.id=MESH_ID; self.operation=self.ADD
        self.pose=pose(); self.meshes=[]; self.mesh_poses=[]
        self.primitives=[]; self.planes=[]; self.subframe_names=[]


def product(matrix,vertices=V,faces=F):
    obj=Obj(); obj.pose=pose(matrix[:3,3])
    obj.meshes=[M(vertices=[M(x=x,y=y,z=z) for x,y,z in vertices],
                  triangles=[M(vertex_indices=list(f)) for f in faces])]
    obj.mesh_poses=[pose()]
    return obj


def scene_for(cls,obj,desired):
    s=cls.__new__(cls)
    s.vertices=V.copy(); s.faces=F.copy(); s.base=desired.copy()
    s.original_product=copy.deepcopy(obj); s.target=None; s.dirty=False
    s.identity_frames=(FRAME,)
    s.budget=AnalysisBudget(float("inf")); s.previous_target=None
    s.moves=s.adds=0; s.pose_move_supported=True
    live=M(world=M(collision_objects=[copy.deepcopy(obj)]))
    s.verify_fake=Mock(); s.read=lambda:live; s.check_background=Mock()
    s.build=product
    def apply(msg):
        if msg.operation==Obj.MOVE:
            live.world.collision_objects[0].pose=copy.deepcopy(msg.pose)
        elif msg.operation==Obj.ADD:
            live.world.collision_objects=[copy.deepcopy(msg)]
        else:
            live.world.collision_objects=[]
    s.apply=Mock(side_effect=apply)
    return s,live


class ATXSceneSyncTests(unittest.TestCase):
    def setUp(self):
        self.desired=np.eye(4); self.desired[0,3]=.725
        self.original=self.desired.copy(); self.original[0,3]-=.013729754

    def test_both_engines_restore_original_pose(self):
        for cls in (_legacy_scene_class(),_fast_scene_class(),StationaryAnalysisScene):
            for baked in (False,True):
                with self.subTest(cls=cls,baked=baked):
                    obj=(product(np.eye(4),V+self.original[:3,3]) if baked
                         else product(self.original))
                    s,live=scene_for(cls,obj,self.desired)
                    s.check_initial_product()
                    np.testing.assert_allclose(s.base,self.original,atol=1e-12)
                    s.apply.assert_not_called()
                    with patch.dict(sys.modules,{"moveit_msgs.msg":M(CollisionObject=Obj)}):
                        s.place(self.desired)
                        check_product(live.world.collision_objects[0],V,F,self.desired)
                        s.restore()
                    self.assertFalse(s.dirty)
                    check_product(live.world.collision_objects[0],V,F,self.original)

    def test_reject_changed_geometry_topology_and_frame(self):
        changed=V.copy(); changed[-1,2]+=.001
        bad_faces=F.copy(); bad_faces[-1]=F[0]
        objects=[product(self.original,changed),product(self.original,V,bad_faces),
                 product(self.original,V*1.01),
                 product(self.original)]
        objects[-1].header.frame_id="unverified"
        for cls in (_legacy_scene_class(),_fast_scene_class(),StationaryAnalysisScene):
            for obj in objects:
                s,_=scene_for(cls,obj,self.desired)
                with self.assertRaisesRegex(RuntimeError,"cannot verify"):
                    s.check_initial_product()
                s.apply.assert_not_called()
                np.testing.assert_array_equal(s.base,self.desired)

    def test_baked_rotation_restored(self):
        original=self.original.copy()
        original[:3,:3]=Rotation.from_euler("xyz",[12,5,-17],degrees=True).as_matrix()
        obj=product(np.eye(4),V@original[:3,:3].T+original[:3,3])
        s,live=scene_for(_fast_scene_class(),obj,self.desired)
        s.check_initial_product()
        np.testing.assert_allclose(s.base,original,atol=1e-12)
        with patch.dict(sys.modules,{"moveit_msgs.msg":M(CollisionObject=Obj)}):
            s.place(self.desired)
            check_product(live.world.collision_objects[0],V,F,self.desired)
            s.restore()
        check_product(live.world.collision_objects[0],V,F,original)

    def test_unchanged_existing_pose_and_original_at3_gate(self):
        s,_=scene_for(_fast_scene_class(),product(self.desired),self.desired)
        s.check_initial_product()
        np.testing.assert_array_equal(s.base,self.desired)
        s.apply.assert_not_called()
        strict,_=scene_for(Session,product(self.original),self.desired)
        with self.assertRaisesRegex(RuntimeError,"does not match"):
            strict.check_initial_product()
        strict.apply.assert_not_called()

    def test_stationary_preflight_after_atx_restores_prior_pose(self):
        prior=self.desired.copy(); prior[0,3]-=.026270246
        s,live=scene_for(StationaryAnalysisScene,product(prior),self.desired)
        s.check_initial_product()
        np.testing.assert_allclose(s.base,prior,atol=1e-12)
        s.apply.assert_not_called()
        # AT2 supplies the selected target, independently of the original live pose.
        with patch.dict(sys.modules,{"moveit_msgs.msg":M(CollisionObject=Obj)}):
            s.place(self.desired)
            check_product(live.world.collision_objects[0],V,F,self.desired)
            s.restore()
        check_product(live.world.collision_objects[0],V,F,prior)
        self.assertFalse(s.dirty)

    def test_external_change_before_place_fails_closed(self):
        s,live=scene_for(_fast_scene_class(),product(self.original),self.desired)
        s.check_initial_product()
        live.world.collision_objects[0].pose.position.y+=.001
        with patch.dict(sys.modules,{"moveit_msgs.msg":M(CollisionObject=Obj)}):
            with self.assertRaisesRegex(RuntimeError,"does not match"):
                s.place(self.desired)
        s.apply.assert_not_called()


if __name__=="__main__":
    unittest.main()
