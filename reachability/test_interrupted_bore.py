"""Regression: recognize real STEP bore walls and never bridge missing wall."""
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/"openarmx-painting-robot"
sys.path.insert(0,str(ROOT))
from core.standard_waypoints import generate
from core.standard_coverage import optimize_coverage
from core.fast_paint_coverage import VTKSurface

PROFILE=dict(standoff_mm=50.,spray_cone_angle_deg=50.,overlap_percent=50.)


def interrupted_tube(radius=160., interrupted=True):
    n=48
    theta=np.arange(n)*2*np.pi/n
    rim=np.column_stack((radius*np.cos(theta),radius*np.sin(theta),np.zeros(n)))
    v=np.concatenate([rim+[0,0,z] for z in (0.,25.,75.,100.)])
    faces=[]
    for layer in range(3):
        for i in range(n):
            if interrupted and layer==1 and 5<=i<15:
                continue
            a=layer*n+i; b=layer*n+(i+1)%n
            faces.extend([(a,b+n,b),(a,a+n,b+n)])
    return v,np.asarray(faces),np.ones(len(faces),int)


class InterruptedBoreTests(unittest.TestCase):
    def test_independent_partial_arcs_and_full_ring_regression(self):
        for interrupted in (False,True):
            v,f,labels=interrupted_tube(interrupted=interrupted)
            allowed=np.ones(len(f),bool)
            surface=VTKSurface(v,f,PROFILE,1.,solid_gun=True)
            result=generate(v,f,labels,allowed,[1],PROFILE,5.,surface=surface,
                            methods={1:"auto"},geometry_tilt_deg=45.)
            info=result["patch_summary"][1]["internal"]
            self.assertEqual(info["interrupted"],interrupted)
            self.assertTrue(result["strokes"])
            self.assertEqual(info["partial_groups"]>0,interrupted)
            for stroke in result["strokes"]:
                self.assertGreaterEqual(len(stroke["points"]),2)
                for item in stroke["points"]:
                    self.assertAlmostEqual(np.linalg.norm(item["nozzle"]-item["surface"]),50.)
                    self.assertFalse(surface.collides(item["nozzle"],-item["normal"]))
                    self.assertTrue(allowed[item["face"]])
                for a,b in zip(stroke["points"],stroke["points"][1:]):
                    self.assertLessEqual(np.linalg.norm(a["nozzle"]-b["nozzle"]),5.+1e-8)
            repairs,coverage=optimize_coverage(v,f,labels,allowed,[1],result["strokes"],
                    PROFILE,5.,result["pitch_mm"],surface,lambda:None,lambda _:None,
                    internal_patches={1})
            self.assertEqual(repairs,[])
            self.assertEqual(coverage["blocked_baseline_strokes"],0)
            self.assertGreater(coverage["after_percent"],0.)

    def test_explicit_exclusion_does_not_enable_partial_routes(self):
        v,f,labels=interrupted_tube()
        allowed=np.ones(len(f),bool); allowed[0]=False
        r=generate(v,f,labels,allowed,[1],PROFILE,5.,methods={1:"auto"})
        self.assertFalse(r["strokes"])
        self.assertIn("excluded",r["patch_summary"][1]["internal"]["reason"])

    def test_repository_valve_recognizes_bore_but_does_not_bypass_clearance(self):
        try:
            from core.step_loader import load_step
            from core.geometry_analyzer import _build_topology_mesh,_segment_faces,_separate_step_bores
            import OCP  # noqa: F401
        except ImportError as exc:
            self.skipTest(str(exc))
        mesh=load_step(ROOT/"models"/"valvemodel.STEP")
        topology,_=_build_topology_mesh(mesh)
        v=np.asarray(mesh.vertices); f=np.asarray(mesh.faces)
        valid=np.asarray(topology.area_faces)>1e-10
        labels=_segment_faces(topology,valid)
        separated=_separate_step_bores(mesh,topology,valid,labels)
        ids=np.asarray(mesh.metadata["triangle_face_ids"])
        wall=np.isin(ids,[21,25])
        self.assertEqual(len(set(separated[wall])),1)
        patch=int(separated[wall][0])
        np.testing.assert_array_equal(separated==patch,wall)
        self.assertTrue(np.all(separated[labels!=labels[wall][0]]==labels[labels!=labels[wall][0]]))
        # Freeze the original configured envelope as the regression fixture;
        # legitimate operator configuration edits must not alter this test.
        profile=dict(PROFILE,gun_body_length_mm=220.,gun_body_diameter_mm=45.,
                     nozzle_length_mm=25.,gun_collision_clearance_mm=2.,nozzle_orifice_mm=1.4)
        r=generate(v,f,separated,wall,[patch],profile,5.,
            methods={patch:"auto"},geometry_tilt_deg=45.)
        info=r["patch_summary"][patch]["internal"]
        self.assertAlmostEqual(info["diameter_mm"],106.,places=2)
        self.assertTrue(info["interrupted"])
        self.assertFalse(r["strokes"])
        self.assertGreater(r["rejected"]["internal_gun_collision"],0)
        self.assertGreater(r["rejected"]["internal_adjacent_standoff"],0)


if __name__=="__main__":
    unittest.main()
