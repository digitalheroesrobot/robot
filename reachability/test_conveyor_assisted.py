"""Headless geometry simulation of conveyor-assisted fixed TCP proposals."""
import ast
from pathlib import Path
import sys
import threading
import unittest
import importlib.util

import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"openarmx-painting-robot"))
from core.conveyor_assisted import generate
from Compute_Backend import ComputeBackend


def plate(length=120.,width=18.):
    return np.array([[0,0,0],[length,0,0],[length,width,0],[0,width,0]],float),np.array([[0,1,2],[0,2,3]])


PROFILE=dict(standoff_mm=50.,spray_cone_angle_deg=30.,overlap_percent=50.)
MOTION=dict(workspace_conveyor_speed_mm_s=30.,workspace_x_min_m=0.,
            workspace_x_max_m=.8,workspace_x_resolution_mm=5.)
CPU=ComputeBackend("cpu",log=lambda _:None)
HAS_VTK=importlib.util.find_spec("vtkmodules") is not None


class ConveyorAssistedTests(unittest.TestCase):
    def run_case(self,v=None,f=None,labels=None,allowed=None,selected=(1,),**kw):
        if v is None:
            v,f=plate()
        if labels is None: labels=np.ones(len(f),int)
        if allowed is None: allowed=np.ones(len(f),bool)
        wp=kw.pop("world_product",np.eye(4))
        wr=kw.pop("world_robot",np.eye(4))
        wr[0,3]=.4
        return generate(v,f,labels,allowed,selected,kw.pop("profile",PROFILE),10.,wp,wr,
            kw.pop("motion",MOTION),kw.pop("paint_speed",150.),kw.pop("cancel",threading.Event()),
            backend=kw.pop("backend",CPU),tilt_deg=kw.pop("tilt_deg",0.),**kw)

    @unittest.skipUnless(HAS_VTK,"VTK geometry simulation unavailable")
    def test_long_flat_surface_one_station_and_correct_time(self):
        v,f=plate(240,18)
        r=self.run_case(v,f)
        self.assertEqual(r["status"],"GEOMETRIC_PREVIEW_ONLY")
        self.assertTrue(r["all_samples_covered"])
        self.assertEqual(len(r["groups"][0]["proposals"]),1)
        p=r["groups"][0]["proposals"][0]
        self.assertAlmostEqual(p["tcp_world_m"][0],.4)
        self.assertGreater(p["end_s"],p["start_s"])
        self.assertAlmostEqual((p["end_x_m"]-p["start_x_m"])*1000/30,p["end_s"]-p["start_s"])
        np.testing.assert_allclose(Rotation.from_quat(p["quaternion_world_xyzw"]).apply([0,0,1]),p["axis_world"])
        np.testing.assert_allclose(r["face_fraction"],1.)

    @unittest.skipUnless(HAS_VTK,"VTK geometry simulation unavailable")
    def test_occluding_unselected_face_blocks_coverage(self):
        v,f=plate()
        v=np.vstack([v,v+[0,0,20]])
        f=np.vstack([f,f+4])
        r=self.run_case(v,f,labels=[1,1,2,2],allowed=[True,True,False,False])
        self.assertEqual(r["covered_area_mm2"],0.)
        self.assertEqual(len(r["groups"][0]["proposals"]),0)
        self.assertFalse(r["all_samples_covered"])
        self.assertGreater(r["groups"][0]["rejected"]["minimum_full_mesh_gap"],0)

    @unittest.skipUnless(HAS_VTK,"VTK geometry simulation unavailable")
    def test_short_remaining_workspace_never_claims_full_coverage(self):
        wp=np.eye(4); wp[0,3]=.39
        r=self.run_case(world_product=wp,motion=dict(MOTION,workspace_x_max_m=.4))
        self.assertLess(r["covered_area_mm2"],r["target_area_mm2"])
        self.assertFalse(r["all_samples_covered"])
        for p in r["groups"][0]["proposals"]:
            self.assertGreaterEqual(p["start_x_m"],.39)
            self.assertLessEqual(p["end_x_m"],.4)

    @unittest.skipUnless(HAS_VTK,"VTK geometry simulation unavailable")
    def test_groups_independent_and_internal_patches_uncredited(self):
        v,f=plate()
        v=np.vstack([v,v+[0,60,0]])
        f=np.vstack([f,f+4])
        r=self.run_case(v,f,labels=[1,1,2,2],selected=(1,2),surface_groups={1:5,2:7},
                        methods={2:"internal_circular"})
        self.assertEqual([g["group_id"] for g in r["groups"]],[5,7])
        self.assertEqual(r["unsupported_patches"],[2])
        self.assertEqual(r["groups"][1]["covered_area_mm2"],0)
        np.testing.assert_allclose(r["face_fraction"][2:],0.)
        self.assertFalse(r["all_samples_covered"])

    def test_configured_speed_and_forward_only(self):
        for motion,paint,text in [(dict(MOTION,workspace_conveyor_speed_mm_s=0.),150.,"zero"),
                (MOTION,20.,"exceeds"),(dict(MOTION,workspace_x_max_m=-.1),150.,"forward")]:
            with self.subTest(message=text),self.assertRaisesRegex(ValueError,text):
                self.run_case(motion=motion,paint_speed=paint)
        event=threading.Event();event.set()
        with self.assertRaisesRegex(RuntimeError,"cancelled"):
            self.run_case(cancel=event)

    @unittest.skipUnless(HAS_VTK,"VTK geometry simulation unavailable")
    def test_rotated_product_world_frame(self):
        wp=np.eye(4); wp[:3,:3]=Rotation.from_euler("z",90,degrees=True).as_matrix()
        v,f=plate(18,120)
        r=self.run_case(v,f,world_product=wp)
        self.assertGreater(r["covered_area_mm2"],0.)
        p=r["groups"][0]["proposals"][0]
        np.testing.assert_allclose(p["axis_world"],[0,0,-1],atol=1e-9)
        self.assertAlmostEqual(p["tcp_world_m"][0],.4)

    @unittest.skipUnless(HAS_VTK,"VTK geometry simulation unavailable")
    def test_time_scales_from_configured_conveyor_speed(self):
        a=self.run_case(motion=MOTION)
        b=self.run_case(motion=dict(MOTION,workspace_conveyor_speed_mm_s=60.))
        np.testing.assert_allclose(a["face_fraction"],b["face_fraction"])
        self.assertAlmostEqual(a["groups"][0]["proposals"][0]["end_s"],
                               2*b["groups"][0]["proposals"][0]["end_s"])

    def test_button_and_preview_never_edit_routes(self):
        path=ROOT/"openarmx-painting-robot/app/main_window.py"
        source=path.read_text()
        self.assertIn('QPushButton("CONVEYOR-ASSISTED WAYPOINTS")',source)
        tree=ast.parse(source)
        funcs=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and
               n.name in {"_generate_conveyor_assisted_waypoints","_conveyor_assisted_completed"}]
        self.assertEqual(len(funcs),2)
        for fn in funcs:
            code=ast.unparse(fn)
            self.assertNotIn("append_route_records",code)
            self.assertNotIn("_interactive_spray_records =",code)
            self.assertNotIn("_confirmed_x_export_state =",code)


if __name__=="__main__":
    unittest.main()
