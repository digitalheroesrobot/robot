"""Headless trimmed annulus and recovery regressions; no robot execution."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from test_conveyor_assisted import HAS_VTK, PROFILE
import test_conveyor_native
from core.conveyor_native import save_surface_coverage_csv


def ring(inner=24., outer=44., count=64):
    a=np.arange(count)*2*np.pi/count
    xy=np.column_stack((np.cos(a),np.sin(a)))
    v=np.vstack((np.c_[inner*xy,np.zeros(count)],np.c_[outer*xy,np.zeros(count)]))
    f=[]
    for i in range(count):
        j=(i+1)%count
        f.extend(((i,i+count,j+count),(i,j+count,j)))
    return v,np.asarray(f)


@unittest.skipUnless(HAS_VTK,"VTK required")
class AnnularTests(unittest.TestCase):
    def evaluate(self, v, f, labels, allowed, methods, selected, **kw):
        base=dict(strokes=[],patch_summary={p:{"method":m,"groups":0} for p,m in methods.items()},
                  pitch_mm=10.,rejected={})
        with patch("core.conveyor_native.standard_generate",return_value=base), \
             patch("core.conveyor_native.optimize_group_coverage",return_value=([],{"blocked_stroke_indices":[]})):
            return test_conveyor_native.NativeTests().case(v,f,labels=labels,allowed=allowed,selected=selected,
                                    paint_speed=20.,**kw)

    def test_two_missing_annuli_recovered_with_true_patch_centers(self):
        v,f=ring()
        v=np.vstack((v,v+[115,0,0]))
        f=np.vstack((f,f+128))
        labels=np.repeat([22,23],len(f)//2)
        result=self.evaluate(v,f,labels,np.ones(len(f),bool),
            {22:"planar_circle",23:"planar_circle"},(22,23),surface_groups={22:1,23:1})
        self.assertEqual(result["baseline_geometry_area_mm2"],0.)
        self.assertEqual(result["coverage_version"],"V5")
        for s in result["surface_coverage"]:
            self.assertTrue(s["protected_recovery"])
            self.assertTrue(s["annular_recovery_eligible"])
            self.assertGreater(s["annular_candidates"],0)
            self.assertGreater(s["potential_area_mm2"],0.)
        self.assertTrue(result["proposals"])
        for p in result["proposals"]:
            self.assertTrue(p["coverage_phase"].startswith("annular_"))
            self.assertIn(p["strategy"],("ANNULAR_SECTOR","ANNULAR_RASTER"))
            local=p["world_tcp_m"]*1000
            local[:,0]-=30*p["times_s"]
            direction=Rotation.from_quat(p["world_quat_xyzw"]).apply([0.,0.,1.])
            center=local+50*direction
            distance=np.minimum(np.linalg.norm(center[:,:2],axis=1),
                                np.linalg.norm(center[:,:2]-[115,0],axis=1))
            self.assertTrue(np.all(distance>=24*np.cos(np.pi/64)-1e-6))
            self.assertTrue(np.all(distance<=44+1e-6))
            self.assertTrue(np.all(np.abs(center[:,2])<1e-6))
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"coverage.csv"
            save_surface_coverage_csv(path,result)
            with path.open() as fp: rows=list(csv.DictReader(fp))
            self.assertTrue(all(int(row["annular_candidates"])>0 for row in rows))

    def test_occluded_annulus_not_credited(self):
        v,f=ring()
        above=np.array([[-60,-60,20],[60,-60,20],[60,60,20],[-60,60,20]])
        vv=np.vstack((v,above))
        ff=np.vstack((f,np.array([[0,1,2],[0,2,3]])+len(v)))
        labels=np.r_[np.ones(len(f),int),[2,2]]
        r=self.evaluate(vv,ff,labels,labels==1,{1:"planar_circle"},(1,))
        self.assertEqual(r["potential_area_mm2"],0.)
        self.assertEqual(r["surface_coverage"][0]["annular_candidates"],0)

    def test_internal_bore_no_annular_recovery(self):
        v,f=ring()
        r=self.evaluate(v,f,np.ones(len(f),int),np.ones(len(f),bool),
                        {1:"internal_bore"},(1,))
        self.assertFalse(r["surface_coverage"][0]["annular_recovery_eligible"])
        self.assertEqual(r["potential_area_mm2"],0.)

if __name__=="__main__": unittest.main()
