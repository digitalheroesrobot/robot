"""Internal spray planning fixtures using the full VTK mesh."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from core.trajectory_reachability import _validate_internal_bore_record, fixed_x_hole_review
from core.standard_waypoints import generate,route_records,prune_geometric_rejections
from core.standard_coverage import optimize_coverage
from core.fast_paint_coverage import VTKSurface
from Waypoint_Alternatives import constraints_from_rows
from Standoff_Search import distance_bounds

PROFILE=dict(standoff_mm=50.,spray_cone_angle_deg=50.,overlap_percent=50.)


def bore(radius,depth,n=48,closed=(),outside=False):
    t=np.arange(n)*2*np.pi/n
    rim=np.column_stack((radius*np.cos(t),radius*np.sin(t),np.zeros(n)))
    v=np.r_[rim,rim+[0,0,depth]]
    f=np.array([(i,(i+1)%n,n+(i+1)%n) for i in range(n)]+[(i,n+(i+1)%n,n+i) for i in range(n)])
    if not outside: f=f[:,::-1]
    labels=[1]*len(f)
    for side in closed:
        start=0 if side<0 else n
        center=len(v)
        v=np.r_[v,[[0,0,0 if side<0 else depth]]]
        f=np.r_[f,[(start+i,start+(i+1)%n,center) for i in range(n)]]
        labels.extend([2 if side<0 else 3]*n)
    return v,f,labels


class InternalBoreTests(unittest.TestCase):
    def setUp(self):
        try: import vtkmodules
        except ImportError: self.skipTest("VTK unavailable")

    def run_bore(self,radius,method,tilt=45,closed=(),outside=False):
        v,f,labels=bore(radius,100.,closed=closed,outside=outside)
        allowed=np.asarray(labels)==1
        surface=VTKSurface(v,f,PROFILE,1.,solid_gun=True)
        result=generate(v,f,labels,allowed,[1],PROFILE,5.,surface=surface,
                        methods={1:method},geometry_tilt_deg=tilt)
        return result,surface,v,f,labels,allowed

    def test_wide_bore_rings_and_helix_preserve_gap_and_spacing(self):
        for method,count in [("internal_circular",4),("internal_helical",1)]:
            result,surface,v,f,labels,allowed=self.run_bore(160.,method)
            self.assertEqual(len(result["strokes"]),count)
            self.assertEqual(result["patch_summary"][1]["internal"]["open_ends"],[-1,1])
            self.assertEqual(result["patch_summary"][1]["internal"]["max_design_tilt_deg"],0.)
            for stroke in result["strokes"]:
                self.assertIn(stroke["internal_entry_side"],(-1,1))
                points=np.asarray([p["nozzle"] for p in stroke["points"]])
                self.assertLessEqual(np.linalg.norm(np.diff(points,axis=0),axis=1).max(),5.+1e-8)
                for p in stroke["points"][::20]:
                    self.assertAlmostEqual(np.linalg.norm(p["nozzle"]-p["surface"]),50.)
                    self.assertFalse(surface.collides(p["nozzle"],-p["normal"]))
                    self.assertGreaterEqual(p["face"],0)
            repairs,cov=optimize_coverage(v,f,labels,allowed,[1],result["strokes"],
                PROFILE,5.,result["pitch_mm"],surface,lambda:None,lambda _:None)
            self.assertEqual(cov["blocked_baseline_strokes"],0)
            self.assertGreater(cov["after_percent"],95.)
            self.assertEqual(repairs,[])

    def test_tilt_rescues_small_bore_without_shortening_axial_distance(self):
        baseline,*_=self.run_bore(85.,"internal_circular",0.)
        self.assertFalse(baseline["strokes"])
        result,*_=self.run_bore(85.,"internal_circular",45.)
        self.assertTrue(result["strokes"])
        self.assertGreater(result["patch_summary"][1]["internal"]["max_design_tilt_deg"],0.)
        self.assertLessEqual(result["patch_summary"][1]["internal"]["max_design_tilt_deg"],45.)
        for s in result["strokes"]:
            for p in s["points"]:
                self.assertAlmostEqual(np.linalg.norm(p["nozzle"]-p["surface"]),50.)
                self.assertGreaterEqual(p["normal"]@p["surface_normal"],np.cos(np.deg2rad(45.))-1e-8)
        records=route_records(result["strokes"],1.,np.eye(4),150.)
        self.assertTrue(all(r["surface_point_source"]=="INTERNAL_BORE_SURFACE" and not r["_hole_route"] for r in records))
        self.assertTrue(any(np.linalg.norm(r["surface_normal_product"]+r["spray_direction_product"])>.01 for r in records))
        self.assertAlmostEqual(records[1]["timestamp"],np.linalg.norm(records[1]["nozzle_point_product"]-records[0]["nozzle_point_product"])/150.)

    def test_watertight_tube_with_annular_end_faces(self):
        n=48
        v,f,labels=bore(160.,100.,n=n)
        extra,outer,_=bore(200.,100.,n=n,outside=True)
        v=np.r_[v,extra]
        f=np.r_[f,outer+2*n]
        labels+= [2]*len(outer)
        for side in (0,1):
            inner=side*n; outside=2*n+side*n
            cap=[]
            for i in range(n):
                j=(i+1)%n
                cap.extend([(inner+i,outside+j,outside+i),(inner+i,inner+j,outside+j)])
            cap=np.array(cap)
            if side: cap=cap[:,::-1]
            f=np.r_[f,cap]; labels += [3+side]*len(cap)
        edges=np.sort(np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])),axis=1)
        self.assertTrue(np.all(np.unique(edges,axis=0,return_counts=True)[1]==2))
        allowed=np.asarray(labels)==1
        surface=VTKSurface(v,f,PROFILE,1.,solid_gun=True)
        result=generate(v,f,labels,allowed,[1],PROFILE,5.,surface=surface,
                        methods={1:"internal_circular"},geometry_tilt_deg=45.)
        self.assertTrue(result["strokes"])
        self.assertEqual(result["patch_summary"][1]["internal"]["open_ends"],[-1,1])
        _,cov=optimize_coverage(v,f,labels,allowed,[1],result["strokes"],PROFILE,5.,
            result["pitch_mm"],surface,lambda:None,lambda _:None)
        self.assertEqual(cov["blocked_baseline_strokes"],0)

    def test_automatic_inward_only_and_narrow_bore_withheld(self):
        r,*_=self.run_bore(160.,"auto")
        self.assertEqual(r["patch_summary"][1]["method"],"internal_circular")
        r,*_=self.run_bore(160.,"auto",outside=True)
        self.assertEqual(r["patch_summary"][1]["method"],"cylindrical_circle")
        r,*_=self.run_bore(35.,"internal_circular")
        self.assertFalse(r["strokes"])

    def test_closed_bore_no_entry_and_no_unscreened_repairs(self):
        r,s,v,f,labels,allowed=self.run_bore(160.,"internal_circular",closed=(-1,1))
        self.assertFalse(r["strokes"])
        self.assertFalse(r["patch_summary"][1]["internal"]["open_ends"])
        repairs,cov=optimize_coverage(v,f,labels,allowed,[1],r["strokes"],PROFILE,5.,r["pitch_mm"],
            s,lambda:None,lambda _:None,internal_patches={1})
        self.assertEqual(repairs,[])
        self.assertEqual(cov["after_percent"],0.)

    def test_excluded_wall_never_bridged_or_repaired(self):
        v,f,labels=bore(160.,100.)
        allowed=np.ones(len(f),bool); allowed[[0,len(f)//2]]=False
        surface=VTKSurface(v,f,PROFILE,1.,solid_gun=True)
        result=generate(v,f,labels,allowed,[1],PROFILE,5.,surface=surface,
                        methods={1:"internal_circular"})
        self.assertFalse(result["strokes"])
        repairs,cov=optimize_coverage(v,f,labels,allowed,[1],[],PROFILE,5.,
            result["pitch_mm"],surface,lambda:None,lambda _:None,internal_patches={1})
        self.assertFalse(repairs)
        self.assertEqual(cov["after_percent"],0.)

    def test_blind_bore_only_one_entry(self):
        result,*_=self.run_bore(160.,"internal_circular",closed=(1,))
        self.assertEqual(result["patch_summary"][1]["internal"]["open_ends"],[-1])
        self.assertTrue(result["strokes"])
        self.assertTrue(all(s["internal_entry_side"]==-1 for s in result["strokes"]))

    def test_internal_group_never_split_after_geometric_removal(self):
        result,*_=self.run_bore(160.,"internal_circular")
        stroke=result["strokes"][0]; n=len(stroke["points"])
        states=["IK_CANDIDATE"]*n
        states[n//2]="GEOMETRY_REJECTED"
        kept,_,info=prune_geometric_rejections([stroke],[states],5.)
        self.assertFalse(kept)
        self.assertEqual(info["rejected"],1)
        self.assertEqual(info["internal_withheld"],n-1)

    def test_internal_requires_configured_gap_and_approved_tilt(self):
        result,*_=self.run_bore(85.,"internal_circular",45.)
        r=route_records(result["strokes"],1.,np.eye(4),150.)[0]
        args=(r,r["nozzle_point_product"],r["quaternion_product_xyzw"],.001)
        _validate_internal_bore_record(*args,50.,True,"robot1",45.,0)
        for d,fixed,robot,tilt in [(75.,True,"robot1",45.),(50.,False,"robot1",45.),
                                  (50.,True,"robot2",45.),(50.,True,"robot1",0.)]:
            with self.assertRaises(ValueError):
                _validate_internal_bore_record(*args,d,fixed,robot,tilt,0)
        r["surface_point_product"]=r["nozzle_point_product"]+r["spray_direction_product"]*40.
        with self.assertRaises(ValueError): fixed_x_hole_review([r],"mm")

    def test_analysis_internal_pose_frozen_not_hole_method(self):
        row=dict(surface_tool_x_m="0",surface_tool_y_m="0",surface_tool_z_m=".075",
                 surface_point_source="INTERNAL_BORE_SURFACE",route_method="SURFACE",
                 working_distance_mm="75",recorded_standoff_m=".075",max_standoff_advance_m=".025")
        bounds=distance_bounds([row])
        self.assertEqual(bounds,{1:0.})
        self.assertEqual(constraints_from_rows([row],bounds),{})
