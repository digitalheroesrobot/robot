"""Offline geometry, record provenance and fixed-world numerical screening."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from core.standard_waypoints import generate, route_records, patch_neighbors, connected_patches
from core.trajectory_csv_import import append_route_records
from Standard_Workspace import screen


PROFILE=dict(standoff_mm=50.,spray_cone_angle_deg=50.,overlap_percent=50.)
V=np.array([[0,0,0],[100,0,0],[100,60,0],[0,60,0]],float)
F=np.array([[0,1,2],[0,2,3]])
class Clear:
    def visible(self,origin,targets): return [True]*len(targets)
    def collides(self,origin,axis): return False


class StandardTests(unittest.TestCase):
    def test_planar_geometry_and_native_record(self):
        result=generate(V,F,[4,4],[1,1],[4],PROFILE,5.,surface=Clear())
        self.assertEqual(len(result["strokes"]),3)
        self.assertAlmostEqual(result["pitch_mm"],23.3153829,places=5)
        for s in result["strokes"]:
            for p in s["points"]:
                np.testing.assert_allclose(p["nozzle"]-p["surface"],[0,0,50],atol=1e-9)
                np.testing.assert_allclose(Rotation.from_quat(p["quat"]).as_matrix()[:,2],[0,0,-1],atol=1e-9)
        transform=np.eye(4);transform[:3,3]=[1,2,3]
        records=route_records(result["strokes"],1000,transform,150)
        np.testing.assert_allclose(records[0]["nozzle_point_world"]-records[0]["nozzle_point_product"],[1,2,3])
        self.assertEqual(records[0]["surface_point_source"],"PICKED_SURFACE")
        self.assertFalse(records[0]["_hole_route"])
        combined=append_route_records(records,records,gap_s=.01)
        self.assertEqual(len(set(x["group_id"] for x in combined)),6)

    def test_exclusion_and_disconnected_patches(self):
        v=np.r_[V,V+[150,0,0]];f=np.r_[F,F+4]
        result=generate(v,f,[1,1,1,1],[1,1,0,0],[1],PROFILE,5.,surface=Clear())
        self.assertTrue(result["strokes"])
        self.assertTrue(all(p["surface"][0]<=100+1e-8 for s in result["strokes"] for p in s["points"]))
        result=generate(v,f,[1,1,1,1],[1,1,1,1],[1],PROFILE,5.,surface=Clear())
        for s in result["strokes"]:
            xs=[p["surface"][0] for p in s["points"]]
            self.assertTrue(max(xs)<=100+1e-8 or min(xs)>=150-1e-8)

    def test_connected_selection_never_includes_excluded_patch(self):
        self.assertEqual(connected_patches(1,patch_neighbors(F,[1,2],[1,1])),{1,2})
        self.assertEqual(connected_patches(1,patch_neighbors(F,[1,2],[1,0])),{1})

    def test_occlusion_splits_not_bridges(self):
        class Block(Clear):
            def visible(self,origin,targets): return [not 35<targets[0][0]<65]
        result=generate(V,F,[1,1],[1,1],[1],PROFILE,5.,surface=Block())
        self.assertGreater(result["rejected"]["occluded"],0)
        for s in result["strokes"]:
            xs=[p["surface"][0] for p in s["points"]]
            self.assertTrue(max(xs)<=35 or min(xs)>=65)

    def test_cylinder_surface_normals_and_exact_standoff(self):
        theta=np.linspace(0,2*np.pi,24,endpoint=False)
        ring=np.column_stack((30*np.cos(theta),30*np.sin(theta),np.zeros(24)))
        vertices=np.r_[ring,ring+[0,0,100]]
        faces=[]
        for i in range(24):
            j=(i+1)%24
            faces.extend(((i,j,j+24),(i,j+24,i+24)))
        faces=np.asarray(faces)
        result=generate(vertices,faces,np.ones(len(faces)),np.ones(len(faces),bool),
                        [1],PROFILE,5.,surface=Clear())
        self.assertTrue(result["strokes"])
        for stroke in result["strokes"]:
            for p in stroke["points"]:
                self.assertAlmostEqual(np.linalg.norm(p["nozzle"]-p["surface"]),50.)
                self.assertGreater(np.dot(p["normal"],p["surface"]*[1,1,0]),28.)
                np.testing.assert_allclose(Rotation.from_quat(p["quat"]).as_matrix()[:,2],-p["normal"],atol=1e-10)

    def test_standoff_minimum_unchanged(self):
        with self.assertRaisesRegex(ValueError,"50 mm"):
            generate(V,F,[1,1],[1,1],[1],dict(PROFILE,standoff_mm=49.),5.,surface=Clear())

    def test_fixed_world_x_per_robot_and_unresolved(self):
        result=generate(V,F,[1,1],[1,1],[1],PROFILE,30.,surface=Clear())
        class Model:
            center=np.zeros(7)
            def solve(self,*args): return None
        product=np.eye(4);product[0,3]=.59
        robot2=np.eye(4);robot2[0,3]=1.
        observed=[]
        def solve(model,pos,orientation,seed,stop):
            observed.append(pos[0])
            return (seed,0.,0.,0.) if pos[0]>0 else None
        with patch("Standard_Workspace.fast_axial_solve",side_effect=solve):
            output=screen(Model(),result["strokes"],product,{"robot1":np.eye(4),"robot2":robot2,"robot3":np.eye(4)})
        self.assertTrue(all(s=="IK_CANDIDATE" for g in output["robot1"] for s in g))
        self.assertTrue(all(s=="UNRESOLVED" for g in output["robot2"] for s in g))
        self.assertTrue(any(x<0 for x in observed))

    def test_budget_cancel_and_vtk_visibility(self):
        with self.assertRaisesRegex(ValueError,"budget"):
            generate(V,F,[1,1],[1,1],[1],PROFILE,1.,surface=Clear(),max_points=2)
        def cancel(): raise RuntimeError("cancelled")
        with self.assertRaisesRegex(RuntimeError,"cancelled"):
            generate(V,F,[1,1],[1,1],[1],PROFILE,5.,surface=Clear(),cancel=cancel)
        try: import vtkmodules
        except ImportError: self.skipTest("VTK unavailable")
        result=generate(V,F,[1,1],[1,1],[1],PROFILE,10.)
        self.assertTrue(result["strokes"])
