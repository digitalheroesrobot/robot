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
    def test_recorded_order_not_numeric_id_order(self):
        rows=[record(9),record(9),record(4,spray_on=False),record(4),record(4),record(2)]
        self.assertEqual(transfer.ordered_group_connections(rows),[(1,3),(4,5)])
        self.assertEqual(transfer.ordered_group_connections([record(1),record(1)]),[])
    def test_repeats_not_supported(self):
        with self.assertRaises(ValueError):
            transfer.transfer_endpoints([record(1,_repeat_count=2),record(2)],0,1)
    def test_legacy_off_boundary_allowed_without_paint_rows(self):
        self.assertEqual(transfer.transfer_endpoints([record(1),record(2,spray_on=False),record(2)],0,2),(0,2))

    def test_indexed_boundary_validation_matches_original(self):
        from unittest.mock import patch
        variants=[[1,1,2,2,3],[1,2,1,3],[9,4,4,2],[1,2,3,2]]
        for variant in variants:
            rows=[record(g,nozzle_point_product=[i,0,0],quaternion_product_xyzw=[0,0,0,1])
                  for i,g in enumerate(variant)]
            rows[-1]["_repeat_count"]=2
            expected={}
            for a,b in transfer.ordered_group_connections(rows):
                try: transfer.transfer_endpoints(rows,a,b)
                except ValueError as exc: expected[a,b]=str(exc)
            from types import SimpleNamespace
            with patch.object(transfer,"plan_transfer",return_value=object()):
                previews,failures=transfer.plan_group_connections(rows,SimpleNamespace(mm_per_unit=1.),PROFILE,5)
            self.assertEqual(failures,expected)
            self.assertEqual(set(previews),set(transfer.ordered_group_connections(rows))-set(expected))


class MathTests(unittest.TestCase):
    def test_transfer_arrows_follow_forward_segments_and_ignore_duplicates(self):
        points = np.array([[0,0,0],[4,0,0],[4,0,0],[4,3,0],[4,3,-2]],dtype=float)
        original = points.copy()
        origins,directions,lengths=transfer.transfer_arrow_markers(points)
        np.testing.assert_array_equal(origins,points[[0,2,3]])
        np.testing.assert_allclose(directions,[[1,0,0],[0,1,0],[0,0,-1]])
        np.testing.assert_allclose(lengths,.85*np.array([4,3,2]))
        np.testing.assert_array_equal(points,original)
        _,reverse,_=transfer.transfer_arrow_markers(points[::-1])
        np.testing.assert_allclose(reverse,-directions[::-1])

    def test_transfer_arrow_direction_uses_display_rotation(self):
        points=np.array([[0,0,0],[5,0,0],[5,5,0]])
        rotation=Rotation.from_euler("z",90,degrees=True)
        transformed=rotation.apply(points)+[10,20,30]
        origins,directions,lengths=transfer.transfer_arrow_markers(transformed)
        np.testing.assert_allclose(origins,transformed[:-1])
        np.testing.assert_allclose(directions,[[0,1,0],[-1,0,0]],atol=1e-12)
        np.testing.assert_allclose(lengths,[4.25,4.25])

    def test_rotation_only_transfer_has_no_travel_arrows(self):
        origins,directions,lengths=transfer.transfer_arrow_markers(np.ones((3,3)))
        self.assertEqual(origins.shape,(0,3))
        self.assertEqual(directions.shape,(0,3))
        self.assertEqual(lengths.shape,(0,))

    def test_spacing_and_quaternions(self):
        controls=[pose([0,0,0]),pose([11,0,0],90)]
        p,q=transfer.interpolate_poses(controls,5)
        np.testing.assert_allclose(p[[0,-1]],[[0,0,0],[11,0,0]])
        self.assertLessEqual(np.linalg.norm(np.diff(p,axis=0),axis=1).max(),5.)
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1.)
        self.assertAlmostEqual((Rotation.from_quat(q[0]).inv()*Rotation.from_quat(q[-1])).magnitude(),np.pi/2)
    def test_corner_is_rounded_and_endpoints_unchanged(self):
        points=[np.array(p,dtype=float) for p in [[0,0,0],[20,0,0],[20,20,0]]]
        rounded=np.asarray(transfer.rounded_polyline(points,10,5))
        np.testing.assert_allclose(rounded[[0,-1]], [points[0],points[-1]])
        self.assertFalse(np.any(np.all(rounded==points[1],axis=1)))
        self.assertTrue(np.any((rounded[:,0]<20)&(rounded[:,1]>0)))
    def test_rotation_only(self):
        p,q=transfer.interpolate_poses([pose([1,2,3]),pose([1,2,3],180)],5)
        self.assertTrue(np.all(p==[1,2,3]))
        self.assertGreater(len(q),2)
    def test_outer_path_does_not_cut_box(self):
        lo=np.array([-5,-5,-5]);hi=-lo
        points=transfer.outside_route(np.array([-6,0,0]),np.array([6,0,0]),lo,hi)
        self.assertGreater(len(points),2)
        self.assertTrue(all(transfer.avoids_box(a,b,lo,hi) for a,b in zip(points,points[1:])))

    def test_edge_samples_avoid_unnecessary_corner_travel(self):
        lo=np.array([-5.,-5.,-5.]);hi=-lo
        a=np.array([-6.,0.,0.]);b=np.array([6.,0.,0.])
        legacy=transfer.outside_route(a,b,lo,hi)
        optimized=transfer.outside_route(a,b,lo,hi,edge_samples=True)
        length=lambda path: np.linalg.norm(np.diff(path,axis=0),axis=1).sum()
        self.assertLess(length(optimized),length(legacy))
        self.assertTrue(all(transfer.avoids_box(x,y,lo,hi)
                            for x,y in zip(optimized,optimized[1:])))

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
    def test_background_preview_uses_private_mesh_and_preserves_path(self):
        vertices=np.array([[-5,-5,0],[5,-5,0],[5,5,0],[-5,5,0]],dtype=float)
        faces=np.array([[0,1,2],[0,2,3]])
        rows=[record(1,nozzle_point_product=[-20,-20,0],quaternion_product_xyzw=pose([0,0,0],90)[1]),
              record(2,nozzle_point_product=[-20,20,0],quaternion_product_xyzw=pose([0,0,0],90)[1])]
        job=transfer.TransferPreviewJob(vertices=vertices,faces=faces,records=rows,profile=PROFILE,
                mm_per_unit=1.,spacing_mm=5.,context="test")
        job.thread.join(10)
        self.assertFalse(job.thread.is_alive())
        kind,result=job.poll()
        self.assertEqual(kind,"done",result)
        previews,failures,pairs,details=result
        self.assertEqual(pairs,[(0,1)])
        self.assertFalse(failures)
        np.testing.assert_allclose(previews[0,1].positions_mm[[0,-1]],[[-20,-20,0],[-20,20,0]])
        self.assertFalse(previews[0,1].spray_on)
        self.assertEqual(job.context,"test")

    def test_background_cancel_never_publishes_stale_preview(self):
        from unittest.mock import patch
        from threading import Event
        started,release=Event(),Event()
        vertices=np.array([[0,0,0],[1,0,0],[0,1,0]],dtype=float)
        rows=[record(1),record(2)]
        def slow(*args,**kwargs):
            started.set(); release.wait(3)
            return {},{}
        with patch.object(transfer,"plan_group_connections",side_effect=slow):
            job=transfer.TransferPreviewJob(vertices=vertices,faces=np.array([[0,1,2]]),
                records=rows,profile=PROFILE,mm_per_unit=1.,spacing_mm=5.,context="old")
            try:
                self.assertTrue(started.wait(3))
                self.assertTrue(job.thread.is_alive())
                job.cancel.set()
            finally:
                release.set(); job.thread.join(5)
            self.assertFalse(job.thread.is_alive())
            self.assertIsNone(job.poll())

    def test_direct_clear_and_not_painting(self):
        result=transfer.plan_transfer(pose([-20,-20,0],90),pose([-20,20,0],90),self.mesh,PROFILE,5)
        self.assertEqual(result.method,"DIRECT")
        self.assertFalse(result.spray_on)
        self.assertAlmostEqual(np.linalg.norm(np.diff(result.positions_mm,axis=0),axis=1).sum(),40.)
    def test_crossing_product_requires_detour(self):
        result=transfer.plan_transfer(pose([-20,0,0],90),pose([20,0,0],-90),self.mesh,PROFILE,5)
        self.assertIsNotNone(result)
        self.assertEqual(result.method,"OUTSIDE_PRODUCT_DETOUR")
        self.assertGreater(np.max(np.abs(result.positions_mm[:,1:])),5.)
        spheres,clearance=transfer.gun_spheres(PROFILE)
        controls=list(zip(result.positions_mm,result.quaternions_xyzw))
        self.assertTrue(transfer.swept_clear(controls,self.mesh,spheres,clearance,5,time.monotonic()+8))
    def test_optimized_detour_shortens_legacy_163mm_path(self):
        result=transfer.plan_transfer(pose([-20,0,0],90),pose([20,0,0],-90),
                                      self.mesh,PROFILE,5)
        self.assertIsNotNone(result)
        distance=np.linalg.norm(np.diff(result.positions_mm,axis=0),axis=1).sum()
        self.assertLess(distance,70.)
        self.assertGreaterEqual(distance,40.)
        spheres,margin=transfer.gun_spheres(PROFILE)
        self.assertTrue(transfer.swept_clear(list(zip(result.positions_mm,result.quaternions_xyzw)),
                                             self.mesh,spheres,margin,5,time.monotonic()+8))

    def test_timeout_during_optimization_keeps_validated_baseline(self):
        from unittest.mock import patch
        route=transfer.outside_route
        def only_baseline(a,b,lo,hi,*,edge_samples=False):
            if edge_samples:
                raise TimeoutError("simulated optimizer timeout")
            return route(a,b,lo,hi,edge_samples=False)
        with patch.object(transfer,"outside_route",side_effect=only_baseline):
            result=transfer.plan_transfer(pose([-20,0,0],90),pose([20,0,0],-90),
                                          self.mesh,PROFILE,5)
        self.assertIsNotNone(result)
        spheres,margin=transfer.gun_spheres(PROFILE)
        self.assertTrue(transfer.swept_clear(list(zip(result.positions_mm,result.quaternions_xyzw)),
                                             self.mesh,spheres,margin,5,time.monotonic()+8))

    def test_batch_reports_partial_failure_without_changing_records(self):
        def row(g,p,angle):
            pos,q=pose(p,angle)
            return record(g,nozzle_point_product=pos.tolist(),quaternion_product_xyzw=q.tolist())
        import copy
        rows=[row(7,[-20,-20,0],90),row(7,[-20,-10,0],90),
              row(2,[-20,20,0],90),row(3,[0,0,0],90)]
        original=copy.deepcopy(rows)
        previews,failures=transfer.plan_group_connections(rows,self.mesh,PROFILE,5)
        self.assertEqual(list(previews),[(1,2)])
        self.assertEqual(list(failures),[(2,3)])
        self.assertEqual(rows,original)
        self.assertFalse(previews[1,2].spray_on)

    def test_batch_budget_reports_all_pending_pairs(self):
        rows=[record(1),record(2),record(3)]
        previews,failures=transfer.plan_group_connections(rows,self.mesh,PROFILE,5,budget_s=0)
        self.assertEqual(previews,{})
        self.assertEqual(len(failures),2)

    def test_actual_hollow_product_axial_entry_and_exit(self):
        # Closed square tube: outer half-width 10 mm, inner half-width 5 mm.
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkPolyData,vtkCellArray
        points=vtkPoints()
        for radius,z in [(10,-10),(10,10),(5,-10),(5,10)]:
            for x,y in [(-1,-1),(1,-1),(1,1),(-1,1)]:
                points.InsertNextPoint(x*radius,y*radius,z)
        cells=vtkCellArray()
        for i in range(4):
            j=(i+1)%4
            for face in [(i,j,j+4,i+4),(i+8,i+12,j+12,j+8),
                         (i,i+8,j+8,j),(i+4,j+4,j+12,i+12)]:
                cells.InsertNextCell(4)
                for k in face: cells.InsertCellPoint(k)
        poly=vtkPolyData();poly.SetPoints(points);poly.SetPolys(cells)
        mesh=transfer.MeshClearance(poly,1.)
        try:
            self.assertEqual(mesh.collision_mode,"SOLID")
            hole=pose([0,0,0])
            outside=pose([30,0,0],-90)
            for start,end,flags in [(hole,outside,dict(start_hole=True)),
                                    (outside,hole,dict(end_hole=True))]:
                result=transfer.plan_transfer(start,end,mesh,PROFILE,5,**flags)
                self.assertIsNotNone(result)
                self.assertEqual(result.method,"HOLE_AXIS_TRANSFER")
                p,q=result.positions_mm,result.quaternions_xyzw
                np.testing.assert_allclose(p[[0,-1]],[start[0],end[0]])
                # While the nozzle is in/near the bore the stroke is axial,
                # with no tilt. Reverse traversal must satisfy the same check.
                if "end_hole" in flags: p,q=p[::-1],q[::-1]
                spheres,margin=transfer.gun_spheres(PROFILE)
                extent=float(np.max(spheres[:,0]+spheres[:,1]))+margin+4.
                safe=transfer.outside_point(hole[0],np.array([0.,0.,-1.]),
                                            mesh.lo-extent,mesh.hi+extent)
                axial=np.flatnonzero(np.linalg.norm(p-safe,axis=1)<1e-8)
                self.assertGreater(len(axial),0)
                i=axial[0]
                np.testing.assert_allclose(p[:i+1,:2],0,atol=1e-9)
                axes=Rotation.from_quat(q[:i+1]).as_matrix()[:,:,2]
                np.testing.assert_allclose(axes,np.tile([0,0,1],(i+1,1)),atol=1e-9)
                self.assertTrue(transfer.swept_clear(list(zip(p,q)),mesh,spheres,margin,5,time.monotonic()+8))
        finally:
            mesh.close()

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
