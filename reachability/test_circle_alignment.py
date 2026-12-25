"""Offline regression for circular seam selection and consistent winding."""
import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from core.standard_waypoints import generate
from core.standard_spray_patterns import orient_circle_chain
from core.standard_coverage import optimize_coverage
from core.fast_paint_coverage import VTKSurface

PROFILE=dict(standoff_mm=50.,spray_cone_angle_deg=50.,overlap_percent=50.)

def mesh(inner=20.,outer=80.,height=0.,n=64):
    theta=np.arange(n)*2*np.pi/n
    radial=np.column_stack((np.cos(theta),np.sin(theta),np.zeros(n)))
    v=np.r_[radial*inner,radial*outer+[0,0,height]]
    f=[]
    for i in range(n):
        j=(i+1)%n
        f.extend(((i,n+i,n+j),(i,n+j,j)))
    return v,np.asarray(f)

def winding(stroke,center,axis):
    points=np.asarray([p["surface"] for p in stroke["points"]])-center
    return np.sum(np.cross(points[:-1],points[1:])@axis)

class CircleAlignment(unittest.TestCase):
    def check_rings(self,strokes,center,axis):
        self.assertGreaterEqual(len(strokes),2)
        for s in strokes:
            self.assertGreater(winding(s,center,axis),0.)
            np.testing.assert_allclose(s["points"][0]["surface"],s["points"][-1]["surface"],atol=1e-6)
        for a,b in zip(strokes,strokes[1:]):
            p=a["points"][-1]["surface"]
            q=np.asarray([x["surface"] for x in b["points"]])
            self.assertLessEqual(np.linalg.norm(q[0]-p),np.min(np.linalg.norm(q-p,axis=1))+0.25)

    def test_planar_rings_and_coverage(self):
        v,f=mesh()
        labels=np.ones(len(f),int)
        allowed=np.ones(len(f),bool)
        surface=VTKSurface(v,f,PROFILE,1.,solid_gun=True)
        r=generate(v,f,labels,allowed,[1],PROFILE,5.,surface=surface,methods={1:"circular"})
        self.check_rings(r["strokes"],np.zeros(3),np.array([0.,0.,1.]))
        _,report=optimize_coverage(v,f,labels,allowed,[1],r["strokes"],PROFILE,5.,r["pitch_mm"],
                                  surface,lambda:None,lambda _:None,max_repairs=0)
        self.assertEqual(report["blocked_stroke_indices"],[])
        self.assertGreater(report["after_percent"],99.)
        p=r["strokes"][-1]["points"][-1]["surface"]
        ref=generate(v,f,labels,allowed,[1],PROFILE,5.,surface=surface,methods={1:"circular"},
                     circle_levels={1:[34.]},circle_start_reference={1:-p})
        self.assertGreater(np.dot(ref["strokes"][0]["points"][0]["surface"],-p),0.)
        repairs,coverage=optimize_coverage(v,f,labels,allowed,[1],r["strokes"][:1],
            PROFILE,5.,r["pitch_mm"],surface,lambda:None,lambda _:None)
        self.assertTrue(repairs)
        self.assertGreater(coverage["after_percent"],coverage["before_percent"])
        self.check_rings(r["strokes"][:1]+repairs,np.zeros(3),np.array([0.,0.,1.]))

    def test_rotated_external_cylinder(self):
        v,f=mesh(80.,80.,70.)
        # mesh winding points inward on the cylinder; flip for exterior.
        f=f[:,::-1]
        rot=Rotation.from_rotvec([.25,-.4,.3]).as_matrix()
        shift=np.array([43.,-27.,12.])
        v=v@rot.T+shift
        axis=rot[:,2]
        if axis[np.argmax(abs(axis))]<0: axis=-axis
        labels=np.ones(len(f),int)
        surface=VTKSurface(v,f,PROFILE,1.,solid_gun=True)
        r=generate(v,f,labels,labels.astype(bool),[1],PROFILE,5.,surface=surface,methods={1:"circular"})
        self.assertEqual(r["patch_summary"][1]["method"],"cylindrical_circle")
        self.check_rings(r["strokes"],shift,axis)

    def test_internal_rings(self):
        v,f=mesh(160.,160.,70.)
        labels=np.ones(len(f),int)
        surface=VTKSurface(v,f,PROFILE,1.,solid_gun=True)
        r=generate(v,f,labels,labels.astype(bool),[1],PROFILE,5.,surface=surface,methods={1:"internal_circular"})
        strokes=r["strokes"]
        self.assertGreaterEqual(len(strokes),2)
        # Internal bore's existing fit defines its rotation direction; no
        # subsequent ring may reverse it or lose its entry-side witness.
        signs=[winding(s,np.zeros(3),np.array([0.,0.,1.])) for s in strokes]
        self.assertTrue(all(x*signs[0]>0 for x in signs))
        for a,b in zip(strokes,strokes[1:]):
            self.assertLess(np.linalg.norm(a["points"][-1]["surface"][:2]-b["points"][0]["surface"][:2]),1e-6)
        for s in strokes:
            self.assertIn(s["internal_entry_side"],(-1,1))
            for p in s["points"]:
                self.assertFalse(surface.collides(p["nozzle"],-p["normal"]))

    def test_open_arc_keeps_endpoints_and_face_provenance(self):
        p=np.array([[1.,0.,0.],[0.,1.,0.],[-1.,0.,0.]])
        pattern=dict(plane_origin=np.zeros(3),normal=np.array([0.,0.,1.]),basis=np.eye(3)[:,:2])
        arc=[(p[2],p[1],3),(p[1],p[0],4)]
        out=orient_circle_chain(arc,pattern,p[1],1e-6)
        np.testing.assert_array_equal(out[0][0],p[0])
        np.testing.assert_array_equal(out[-1][1],p[2])
        self.assertEqual([x[2] for x in out],[4,3])

    def test_contour_remains_serpentine(self):
        v=np.array([[0,0,0],[100,0,0],[100,60,0],[0,60,0]],float)
        f=np.array([[0,1,2],[0,2,3]])
        r=generate(v,f,[1,1],[1,1],[1],PROFILE,5.,methods={1:"contour"})
        strokes=r["strokes"]
        self.assertGreaterEqual(len(strokes),2)
        directions=[s["points"][-1]["surface"]-s["points"][0]["surface"] for s in strokes]
        for a,b in zip(directions,directions[1:]): self.assertLess(np.dot(a,b),0.)

if __name__=="__main__": unittest.main()
