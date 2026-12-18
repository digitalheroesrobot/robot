"""Pure regression tests for automatic CAD collision registration (no ROS runtime)."""
import copy
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from Product_Collision import (OBJECT_ID, geometry, synchronize, registered_product_matches,
                               frame_transform, rigid)


def pos(v):
    return NS(x=float(v[0]),y=float(v[1]),z=float(v[2]))


def quat(q):
    return NS(x=float(q[0]),y=float(q[1]),z=float(q[2]),w=float(q[3]))


def make(vertices, faces, pose, frame):
    mesh=NS(vertices=[pos(v) for v in vertices],
            triangles=[NS(vertex_indices=[int(x) for x in f]) for f in faces])
    p=NS(position=pos(pose[:3,3]),orientation=quat(Rotation.from_matrix(pose[:3,:3]).as_quat()))
    return NS(id=OBJECT_ID,header=NS(frame_id=frame),meshes=[mesh],mesh_poses=[p])


class RegistrationTests(unittest.TestCase):
    def setUp(self):
        self.v,self.f=geometry([[0.,0.,0.],[100.,0.,0.],[0.,100.,0.]],[[0,1,2]],.001)
        self.world=np.eye(4)
        self.world[:3,3]=[.59,.005,1.2]
        self.world[:3,:3]=Rotation.from_euler("xyz",[126.,17.,107.],degrees=True).as_matrix()
        self.base_world=np.eye(4)
        self.base_world[:3,:3]=Rotation.from_euler("z",180,degrees=True).as_matrix()
        self.base_world[:3,3]=[.94,.655,-.8]
        self.robot=self.base_world@self.world
        tf=NS(header=NS(frame_id="base"),child_frame_id="world",
              transform=NS(translation=pos(self.base_world[:3,3]),
                           rotation=quat(Rotation.from_matrix(self.base_world[:3,:3]).as_quat())))
        self.other=NS(id="other_obstacle")
        self.scene=NS(world=NS(collision_objects=[self.other]),fixed_frame_transforms=[tf])
        self.writes=[]
    def apply(self,obj):
        self.writes.append(copy.deepcopy(obj))
        self.scene.world.collision_objects=[o for o in self.scene.world.collision_objects if o.id!=OBJECT_ID]+[copy.deepcopy(obj)]
    def sync(self,robot=None):
        return synchronize(lambda:self.scene,self.apply,make,lambda *a:None,self.v,self.f,
                           self.world,self.robot if robot is None else robot,"base")
    def test_missing_valve_is_added_at_configured_world_pose(self):
        self.assertEqual(self.sync(),"registered and verified")
        self.assertEqual(len(self.writes),1)
        self.assertIs(self.scene.world.collision_objects[0],self.other)
        np.testing.assert_allclose([self.robot[0,3],self.robot[1,3],self.robot[2,3]],[.35,.65,.4])
        self.assertTrue(registered_product_matches(self.scene,self.v,self.f,self.robot,"base",lambda *a:None))
        np.testing.assert_allclose([self.writes[0].mesh_poses[0].position.x,
                                    self.writes[0].mesh_poses[0].position.z],[.35,.4])
        self.assertEqual(self.writes[0].header.frame_id,"base")
        np.testing.assert_allclose([self.writes[0].meshes[0].vertices[1].x], [.1])
    def test_stale_pose_094_is_replaced_not_duplicated(self):
        stale=self.world.copy()
        stale[0,3]=.94
        self.scene.world.collision_objects.append(make(self.v,self.f,stale,"world"))
        self.assertEqual(self.sync(),"registered and verified")
        self.assertEqual(len([o for o in self.scene.world.collision_objects if o.id==OBJECT_ID]),1)
        self.assertAlmostEqual(self.writes[0].mesh_poses[0].position.x,.35)
    def test_matching_geometry_and_pose_is_idempotent(self):
        self.scene.world.collision_objects.append(make(self.v,self.f,self.world,"world"))
        self.assertEqual(self.sync(),"already registered")
        self.assertEqual(self.writes,[])
    def test_mesh_vertex_reordering_is_not_a_geometry_change(self):
        self.scene.world.collision_objects.append(make(self.v[[2,0,1]],np.array([[1,2,0]]),self.world,"world"))
        self.assertEqual(self.sync(),"already registered")
        self.assertEqual(self.writes,[])
    def test_wrong_geometry_is_replaced(self):
        self.scene.world.collision_objects.append(make(self.v*2,self.f,self.world,"world"))
        self.assertEqual(self.sync(),"registered and verified")
        self.assertEqual(len(self.writes),1)
    def test_local_moveit_world_identity_is_not_factory_world(self):
        # Actual supplied URDF: fixed world->openarmx_body_link0 is identity,
        # while Robot Settings installs robot1 at .94/.655/.8 with 180° yaw.
        tf=self.scene.fixed_frame_transforms[0]
        tf.transform.translation=pos([0.,0.,0.])
        tf.transform.rotation=quat([0.,0.,0.,1.])
        self.assertEqual(self.sync(),"registered and verified")
        self.assertEqual(self.writes[0].header.frame_id,"base")
        self.assertAlmostEqual(self.writes[0].mesh_poses[0].position.x,.35)
        self.assertTrue(registered_product_matches(self.scene,self.v,self.f,self.robot,"base",lambda *a:None))
    def test_base_frame_registration_does_not_require_factory_world_tf(self):
        self.scene.fixed_frame_transforms=[]
        self.assertEqual(self.sync(),"registered and verified")
        self.assertEqual(self.writes[0].header.frame_id,"base")
    def test_unresolvable_existing_collision_frame_is_not_silently_accepted(self):
        self.scene.fixed_frame_transforms=[]
        self.scene.world.collision_objects.append(make(self.v,self.f,self.world,"unknown"))
        with self.assertRaisesRegex(ValueError,"transform unavailable"):
            self.sync()
        self.assertEqual(self.writes,[])
    def test_readback_in_local_world_uses_actual_tf(self):
        # MoveIt may normalize the collision object header to its local world.
        tf=self.scene.fixed_frame_transforms[0]
        tf.transform.translation=pos([0.,0.,0.])
        tf.transform.rotation=quat([0.,0.,0.,1.])
        def apply_as_local_world(obj):
            changed=copy.deepcopy(obj)
            changed.header.frame_id="world"
            self.apply(changed)
        self.assertEqual(synchronize(lambda:self.scene,apply_as_local_world,make,lambda *a:None,
                         self.v,self.f,self.world,self.robot,"base"),"registered and verified")
    def test_unconfirmed_scene_updates_fail(self):
        self.apply=lambda obj:None
        with self.assertRaisesRegex(RuntimeError,"not verified"):
            self.sync()
    def test_invalid_geometry_or_pose_fails(self):
        with self.assertRaises(ValueError):
            geometry(self.v,[[0,1,9]],.001)
        with self.assertRaises(ValueError):
            geometry(self.v,self.f,-1)
        bad=np.eye(4);bad[0,0]=2
        with self.assertRaises(ValueError):
            rigid(bad)
    def test_payload_contains_exact_loaded_cad_and_both_poses(self):
        path=Path(__file__).resolve().parents[1]/"openarmx-painting-robot/core/product_collision.py"
        spec=importlib.util.spec_from_file_location("payload_module",path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temp:
            file=Path(temp)/"product.npz"
            module.save_collision_payload(file,NS(vertices=self.v*1000,faces=self.f),"mm",
                                          self.world,self.robot,"base")
            with np.load(file,allow_pickle=False) as data:
                np.testing.assert_allclose(data["vertices"]*float(data["scale"]),self.v)
                np.testing.assert_array_equal(data["faces"],self.f)
                np.testing.assert_allclose(data["world"],self.world)
                np.testing.assert_allclose(data["robot"],self.robot)
                self.assertEqual(str(data["frame"].item()),"base")


if __name__=="__main__":
    unittest.main()
