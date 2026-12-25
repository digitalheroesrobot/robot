"""Real VTK mesh simulations of corner repair; no ROS or hardware motion."""
import math
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

from core.standard_waypoints import generate,route_records
from core.standard_coverage import optimize_coverage,optimize_group_coverage
from core.standard_clearance import AdjacentStandoff
from core.standard_x_coverage import build_index,final_group_coverage
from core.fast_paint_coverage import VTKSurface,_triangle_samples,cone_hit_indices,route_samples,coverage_pose_samples
from core.compute_backend import get_backend

PROFILE=dict(standoff_mm=50.,spray_cone_angle_deg=50.,overlap_percent=50.)
CANCEL=lambda:None
PROGRESS=lambda _:None

def mesh(angle):
    a=math.radians(angle)
    v=np.array([[0,0,0],[0,60,0],[60,0,0],[60,60,0],
                [-60*math.cos(a),0,60*math.sin(a)],[-60*math.cos(a),60,60*math.sin(a)]])
    f=np.array([[0,2,3],[0,3,1],[0,1,5],[0,5,4]])
    return v,f,np.array([1,1,2,2]),np.ones(4,bool)

class BoundaryTests(unittest.TestCase):
    def setUp(self):
        try: import vtkmodules
        except ImportError: self.skipTest("VTK unavailable")

    def fixture(self,angle):
        v,f,labels,allowed=mesh(angle)
        surface=VTKSurface(v,f,PROFILE,1.,solid_gun=True)
        return v,f,labels,allowed,surface,AdjacentStandoff(v,f,labels)

    def repair(self,fixture,strokes,**kwargs):
        v,f,labels,allowed,surface,clearance=fixture
        return optimize_coverage(v,f,labels,allowed,[1,2],strokes,PROFILE,5.,23.3,
                                 surface,CANCEL,PROGRESS,clearance=clearance,**kwargs)

    def assert_valid(self,fixture,strokes,tilt=45.):
        v,f,labels,allowed,surface,clearance=fixture
        for stroke in strokes:
            if stroke.get("pattern") not in ("boundary_repair","surface_offset_repair"): continue
            for p in stroke["points"]:
                np.testing.assert_allclose(p["nozzle"]-p["surface"],stroke.get("exterior_standoff_mm",50.)*p["normal"],atol=1e-7)
                np.testing.assert_allclose(Rotation.from_quat(p["quat"]).as_matrix()[:,2],-p["normal"],atol=1e-8)
                self.assertGreaterEqual(p["normal"]@p["surface_normal"],math.cos(math.radians(tilt))-1e-8)
                self.assertGreaterEqual(surface.closest_point(p["nozzle"])[2],50.-1e-6)
                self.assertTrue(surface.visible(p["nozzle"],[p["surface"]])[0])
                self.assertFalse(surface.collides(p["nozzle"],-p["normal"]))
                self.assertEqual(stroke["patch_id"],labels[p["face"]])
            for a,b in zip(stroke["points"],stroke["points"][1:]):
                self.assertLessEqual(np.linalg.norm(a["nozzle"]-b["nozzle"]),5.+1e-8)
            poses=route_samples([dict(position_mm=p["nozzle"],direction=-p["normal"],spray_on=True,
                                 stroke_id=0,group_id=0) for p in stroke["points"]],2.5,angle_deg=2.5)
            for nozzle,axis in poses:
                self.assertFalse(surface.collides(nozzle,axis))
                self.assertFalse(clearance.too_close(nozzle,stroke["patch_id"],50.))
                self.assertGreaterEqual(surface.closest_point(nozzle)[2],50.-1e-6)

    def test_adaptive_exterior_distance_preserves_clearance_and_index(self):
        fixture=self.fixture(90)
        v,f,labels,allowed,surface,clearance=fixture
        profile=dict(PROFILE,exterior_repair_max_standoff_mm=100.)
        _,old=self.repair(fixture,[],boundary_seconds=0)
        extra,new=optimize_coverage(v,f,labels,allowed,[1,2],[],profile,5.,23.3,
            surface,CANCEL,PROGRESS,clearance=clearance,boundary_seconds=0)
        adaptive=[s for s in extra if "exterior_standoff_mm" in s]
        self.assertTrue(adaptive)
        self.assertGreater(new["after_percent"],old["after_percent"]+5.)
        self.assert_valid(fixture,extra)
        self.assertTrue(all(50.<s["exterior_standoff_mm"]<=100. for s in adaptive))
        for stroke in extra: stroke["surface_group_id"]=1
        index=build_index(v,f,labels,allowed,{1:1,2:1},extra,profile,5.,surface,CANCEL,PROGRESS)
        self.assertAlmostEqual(final_group_coverage(index,extra)["1"]["coverage_percent"],new["after_percent"])
        records=route_records(adaptive,1.,np.eye(4),150.)
        snapshot=[dict(position_mm=r["nozzle_point_product"],direction=r["spray_direction_product"],
                       stroke_id=r["stroke_id"],group_id=r["group_id"],spray_on=True,
                       _exterior_standoff_mm=r["_exterior_standoff_mm"]) for r in records]
        poses=coverage_pose_samples(snapshot,2.5,profile,50.)
        self.assertTrue(poses)
        self.assertTrue(all(50.<d<=100. for _,_,d in poses))
        with self.assertRaises(ValueError):
            coverage_pose_samples(snapshot,2.5,PROFILE,50.)

    def test_concave_seam_recovers_rejected_coverage(self):
        fixture=self.fixture(45)
        v,f,labels,allowed,surface,clearance=fixture
        standard=generate(v,f,labels,allowed,[1,2],PROFILE,5.,surface=surface,clearance=clearance)
        self.assertGreater(standard["rejected"]["adjacent_face_standoff"],0)
        self.assertTrue(standard["strokes"])
        _,old=self.repair(fixture,standard["strokes"],boundary_seconds=0,offset_repair_enabled=False)
        extra,new=self.repair(fixture,standard["strokes"])
        self.assertGreater(new["after_percent"],old["after_percent"]+5.)
        self.assertTrue(new["all_samples_covered"])
        self.assertGreater(new["boundary_repair_strokes"],0)
        self.assert_valid(fixture,extra)

    def test_offset_recovery_without_shared_edge_search(self):
        fixture=self.fixture(45)
        v,f,labels,allowed,surface,clearance=fixture
        baseline=generate(v,f,labels,allowed,[1,2],PROFILE,5.,surface=surface,clearance=clearance)["strokes"]
        _,old=self.repair(fixture,baseline,boundary_seconds=0,offset_repair_enabled=False)
        extra,report=self.repair(fixture,baseline,boundary_seconds=0)
        offset=[s for s in extra if s.get("pattern")=="surface_offset_repair"]
        self.assertTrue(offset)
        self.assertGreater(report["after_percent"],old["after_percent"]+5.)
        self.assert_valid(fixture,offset)
        _,rechecked=self.repair(fixture,baseline+extra,max_repairs=0)
        self.assertEqual(rechecked["blocked_stroke_indices"],[])
        self.assertAlmostEqual(rechecked["after_percent"],report["after_percent"])

    def test_convex_dual_stroke_and_world_x_index(self):
        fixture=self.fixture(-45)
        v,f,labels,allowed,surface,clearance=fixture
        # Deliberately omit baseline to isolate the shared edge search.
        extra,new=self.repair(fixture,[],repair_seconds=0.,max_boundary_attempts=1)
        self.assertEqual(new["dual_surface_strokes"],1)
        self.assertEqual(len(extra),1)
        self.assertTrue(extra[0]["boundary_dual"])
        self.assert_valid(fixture,extra)
        # Independently confirm BOTH actual faces receive sampled spray.
        class Stop:
            def is_set(self): return False
        half=math.radians(25.)
        points,ids,weights,cross,areas=_triangle_samples(v,f,allowed,5.,Stop(),100000)
        normals=cross/(2*areas[:,None])
        tree=cKDTree(points)
        for p in extra[0]["points"]:
            hits=cone_hit_indices(p["nozzle"],-p["normal"],points,ids,normals,tree,
                     np.zeros(len(points),bool),math.tan(half),(50/math.cos(half))*1.15,
                     50/math.cos(half)**2*1.15,surface,CANCEL,backend=get_backend("cpu"))
            self.assertEqual(set(labels[ids[hits]]),{1,2})
        # All downstream geometry/index/provenance mechanisms accept the
        # actual hit points, not synthetic averaged surface normals.
        extra[0]["surface_group_id"]=1
        records=route_records(extra,1.,np.eye(4),150.)
        self.assertTrue(all(r["surface_point_source"]=="PICKED_SURFACE" for r in records))
        index=build_index(v,f,labels,allowed,{1:1,2:1},extra,PROFILE,5.,surface,CANCEL,PROGRESS)
        stats=final_group_coverage(index,extra)["1"]
        self.assertGreater(stats["coverage_percent"],0.)
        _,rechecked=self.repair(fixture,extra,max_repairs=0)
        self.assertEqual(rechecked["blocked_stroke_indices"],[])
        self.assertAlmostEqual(stats["coverage_percent"],rechecked["after_percent"])

    def test_group_isolation_and_excluded_neighbor(self):
        fixture=self.fixture(-45)
        v,f,labels,allowed,surface,clearance=fixture
        extra,report=optimize_group_coverage(v,f,labels,allowed,[1,2],[],PROFILE,5.,23.3,
            surface,CANCEL,PROGRESS,assignments={1:1,2:2},clearance=clearance,
            repair_seconds=0,max_boundary_attempts=1)
        self.assertEqual(report["dual_surface_strokes"],0)
        self.assertEqual({s["patch_id"] for s in extra},{1,2})
        self.assertTrue(all(not s["boundary_dual"] for s in extra))
        self.assert_valid(fixture,extra)
        excluded=np.array([True,True,False,False])
        extra,report=optimize_coverage(v,f,labels,excluded,[1],[],PROFILE,5.,23.3,
            surface,CANCEL,PROGRESS,clearance=clearance,repair_seconds=0,max_boundary_attempts=3)
        self.assertEqual(extra,[])
        self.assertEqual(report["dual_surface_strokes"],0)

    def test_both_borders_of_one_selected_surface(self):
        # A central panel with two approved but unselected convex neighbours.
        v=np.array([[0,0,0],[0,60,0],[60,0,0],[60,60,0],
                    [-40,0,-40],[-40,60,-40],[100,0,-40],[100,60,-40]],float)
        f=np.array([[0,2,3],[0,3,1],[0,1,5],[0,5,4],[2,6,7],[2,7,3]])
        labels=np.array([1,1,2,2,3,3]); allowed=np.ones(len(f),bool)
        surface=VTKSurface(v,f,PROFILE,1.,solid_gun=True)
        clearance=AdjacentStandoff(v,f,labels)
        fixture=(v,f,labels,allowed,surface,clearance)
        # Supply a central baseline that leaves uncovered strips on each side.
        points=[dict(surface=np.array([30.,y,0.]),nozzle=np.array([30.,y,50.]),
                     normal=np.array([0.,0.,1.]),face=0) for y in np.linspace(0,60,13)]
        baseline=[dict(patch_id=1,points=points)]
        extra,report=optimize_coverage(v,f,labels,allowed,[1],baseline,PROFILE,5.,23.3,
            surface,CANCEL,PROGRESS,clearance=clearance,repair_seconds=0,
            max_repairs=2,max_boundary_attempts=2)
        self.assertEqual({s["boundary_neighbor_patch"] for s in extra},{2,3})
        self.assertTrue(all(s["patch_id"]==1 and not s["boundary_dual"] for s in extra))
        self.assertGreater(report["after_percent"],report["before_percent"]+10.)
        self.assertFalse(np.any(report["target_mask"][labels!=1]))
        self.assertFalse(np.any(report["face_fraction"][labels!=1]))
        self.assert_valid(fixture,extra)

    def test_tight_corner_not_falsely_credited_and_collision_blocks(self):
        fixture=self.fixture(90)
        v,f,labels,allowed,surface,clearance=fixture
        extra,report=self.repair(fixture,[],repair_seconds=0,max_boundary_attempts=4)
        self.assertFalse(report["all_samples_covered"])
        self.assert_valid(fixture,extra)
        fixture=self.fixture(-45)
        fixture[4].collides=lambda *_:True
        extra,report=self.repair(fixture,[],repair_seconds=0,max_boundary_attempts=2)
        self.assertEqual(extra,[])
        self.assertEqual(report["after_percent"],0.)

    def test_zero_tilt_and_special_methods_preserved(self):
        fixture=self.fixture(-45)
        extra,_=self.repair(fixture,[],repair_seconds=0,max_boundary_attempts=1,geometry_tilt_deg=0.)
        self.assert_valid(fixture,extra,0.)
        extra,report=self.repair(fixture,[],repair_seconds=0,max_boundary_attempts=2,internal_patches={2})
        self.assertEqual(extra,[])
        self.assertEqual(report["boundary_repair_strokes"],0)
        extra,report=self.repair(fixture,[],repair_seconds=0,max_boundary_attempts=2,circular_patches={1,2})
        self.assertEqual(extra,[])
        self.assertEqual(report["boundary_repair_strokes"],0)

if __name__=="__main__":
    unittest.main()
