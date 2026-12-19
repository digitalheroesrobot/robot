"""Offline geometry and interaction contract tests for CAD spray-OFF previews."""
import importlib.util
from pathlib import Path
import sys
import time
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

path=Path(__file__).resolve().parents[1]/"openarmx-painting-robot/core/transfer_preview.py"
spec=importlib.util.spec_from_file_location("transfer_preview_test",path)
transfer=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=transfer
spec.loader.exec_module(transfer)

def record(g, **kwargs):
    return dict(group_id=g,stroke_id=g-1,**kwargs)

def pose(p, angle=0):
    return np.asarray(p,dtype=float),Rotation.from_euler("y",angle,degrees=True).as_quat()

PROFILE=dict(gun_body_length_mm=10,gun_body_diameter_mm=4,nozzle_length_mm=2,
             nozzle_orifice_mm=.5,gun_collision_clearance_mm=.5)

class SelectionTests(unittest.TestCase):
    def test_only_end_to_start_in_order(self):
        rows=[record(1),record(1),record(2),record(2),record(3)]
        self.assertEqual(transfer.transfer_endpoints(rows,1,2),(1,2))
        for a,b in [(0,2),(1,3),(2,1),(1,4),(0,1),(None,2)]:
            with self.subTest(a=a,b=b),self.assertRaises(ValueError):
                transfer.transfer_endpoints(rows,a,b)
    def test_repeats_not_supported(self):
        with self.assertRaises(ValueError):
            transfer.transfer_endpoints([record(1,_repeat_count=2),record(2)],0,1)
    def test_legacy_off_boundary_allowed_without_paint_rows(self):
        self.assertEqual(transfer.transfer_endpoints([record(1),record(2,spray_on=False),record(2)],0,2),(0,2))

class MathTests(unittest.TestCase):
    def test_spacing_and_quaternions(self):
        controls=[pose([0,0,0]),pose([11,0,0],90)]
        p,q=transfer.interpolate_poses(controls,5)
        np.testing.assert_allclose(p[[0,-1]],[[0,0,0],[11,0,0]])
        self.assertLessEqual(np.linalg.norm(np.diff(p,axis=0),axis=1).max(),5.)
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1.)
        self.assertAlmostEqual((Rotation.from_quat(q[0]).inv()*Rotation.from_quat(q[-1])).magnitude(),np.pi/2)
    def test_rotation_only(self):
        p,q=transfer.interpolate_poses([pose([1,2,3]),pose([1,2,3],180)],5)
        self.assertTrue(np.all(p==[1,2,3]))
        self.assertGreater(len(q),2)
    def test_outer_path_does_not_cut_box(self):
        lo=np.array([-5,-5,-5]);hi=-lo
        points=transfer.outside_route(np.array([-6,0,0]),np.array([6,0,0]),lo,hi)
        self.assertGreater(len(points),2)
        self.assertTrue(all(transfer.avoids_box(a,b,lo,hi) for a,b in zip(points,points[1:])))

try:
    from vtkmodules.vtkFiltersSources import vtkCubeSource, vtkPlaneSource
except ImportError:
    vtkCubeSource=None

@unittest.skipIf(vtkCubeSource is None,"VTK unavailable")
class MeshTests(unittest.TestCase):
    def setUp(self):
        src=vtkCubeSource();src.SetXLength(10);src.SetYLength(10);src.SetZLength(10);src.Update()
        self.mesh=transfer.MeshClearance(src.GetOutput(),1.)
    def tearDown(self):
        self.mesh.close()
    def test_direct_clear_and_not_painting(self):
        result=transfer.plan_transfer(pose([-20,-20,0],90),pose([-20,20,0],90),self.mesh,PROFILE,5)
        self.assertEqual(result.method,"DIRECT")
        self.assertFalse(result.spray_on)
    def test_crossing_product_requires_detour(self):
        result=transfer.plan_transfer(pose([-20,0,0],90),pose([20,0,0],-90),self.mesh,PROFILE,5)
        self.assertIsNotNone(result)
        self.assertEqual(result.method,"OUTSIDE_PRODUCT_DETOUR")
        self.assertGreater(np.max(np.abs(result.positions_mm[:,1:])),5.)
        spheres,clearance=transfer.gun_spheres(PROFILE)
        controls=list(zip(result.positions_mm,result.quaternions_xyzw))
        self.assertTrue(transfer.swept_clear(controls,self.mesh,spheres,clearance,5,time.monotonic()+8))
    def test_collision_between_sparse_endpoints_not_missed(self):
        spheres,clearance=transfer.gun_spheres(PROFILE)
        controls=[pose([-30,0,0],90),pose([30,0,0],90)]
        self.assertFalse(transfer.swept_clear(controls,self.mesh,spheres,clearance,100,time.monotonic()+8))
    def test_closed_solid_still_rejects_interior(self):
        self.assertEqual(self.mesh.collision_mode,"SOLID")
        self.assertFalse(self.mesh.free(np.zeros(3),.1,check_inside=True))

    def test_open_mesh_surface_preview_and_crossing_rejection(self):
        src=vtkPlaneSource()
        src.SetOrigin(-10,-10,0);src.SetPoint1(10,-10,0);src.SetPoint2(-10,10,0)
        src.Update()
        mesh=transfer.MeshClearance(src.GetOutput(),1.)
        try:
            self.assertEqual(mesh.collision_mode,"SURFACE_ONLY")
            self.assertIsNone(mesh.inside)
            self.assertFalse(mesh.free(np.zeros(3),.1,check_inside=True))
            clear=transfer.plan_transfer(pose([-20,-20,20],180),pose([20,-20,20],180),mesh,PROFILE,5)
            self.assertIsNotNone(clear)
            self.assertEqual(clear.collision_mode,"SURFACE_ONLY")
            self.assertFalse(clear.spray_on)
            spheres,margin=transfer.gun_spheres(PROFILE)
            self.assertFalse(transfer.swept_clear(
                [pose([0,0,-30]),pose([0,0,30])],mesh,spheres,margin,100,time.monotonic()+8))
            detour=transfer.plan_transfer(pose([0,0,-20]),pose([0,0,20],180),mesh,PROFILE,5)
            self.assertIsNotNone(detour)
            self.assertEqual(detour.method,"OUTSIDE_PRODUCT_DETOUR")
            self.assertEqual(detour.collision_mode,"SURFACE_ONLY")
        finally:
            mesh.close()

    def test_near_duplicate_cube_seams_repaired_without_mutating_input(self):
        from vtkmodules.vtkCommonDataModel import vtkPolyData
        from vtkmodules.util.numpy_support import vtk_to_numpy
        from vtkmodules.vtkFiltersModeling import vtkSelectEnclosedPoints
        src=vtkCubeSource();src.SetXLength(10);src.SetYLength(10);src.SetZLength(10);src.Update()
        mesh_input=vtkPolyData();mesh_input.DeepCopy(src.GetOutput())
        points=mesh_input.GetPoints()
        normals=vtk_to_numpy(mesh_input.GetPointData().GetNormals())
        for i in range(points.GetNumberOfPoints()):
            points.SetPoint(i,np.asarray(points.GetPoint(i))+.0003*normals[i])
        points.Modified()
        original=vtk_to_numpy(points.GetData()).copy()
        mesh=transfer.MeshClearance(mesh_input,1.)
        try:
            self.assertEqual(mesh.collision_mode,"REPAIRED_SOLID")
            self.assertEqual(len(mesh.locators),2)
            self.assertFalse(mesh.free(np.zeros(3),.1,check_inside=True))
            self.assertFalse(vtkSelectEnclosedPoints.IsSurfaceClosed(mesh.mesh))
            np.testing.assert_array_equal(vtk_to_numpy(points.GetData()),original)
        finally:
            mesh.close()

    def test_empty_mesh_rejected(self):
        from vtkmodules.vtkCommonDataModel import vtkPolyData
        with self.assertRaises(ValueError):
            transfer.MeshClearance(vtkPolyData(),1.)
    def test_no_preview_if_endpoint_collides(self):
        self.assertIsNone(transfer.plan_transfer(pose([0,0,0],90),pose([20,0,0],-90),self.mesh,PROFILE,5))
