"""Fast coverage checks on real triangle geometry, independent of Qt/ROS."""
import importlib.util
from pathlib import Path
import sys
from threading import Event
import time
import unittest

import numpy as np

APP = Path(__file__).resolve().parents[1] / "openarmx-painting-robot"
sys.path.insert(0,str(APP))
from core.fast_paint_coverage import (analyse, route_samples, _triangle_samples,
                                      CoverageCancelled, CoverageJob, CoverageResult)

VTK = importlib.util.find_spec("vtkmodules") is not None


def square(x=0., z=0., half=10.):
    return np.array([[x-half,-half,z],[x+half,-half,z],
                     [x+half,half,z],[x-half,half,z]])


def record(x=0., z=50., direction=(0,0,-1), stroke=1, group=1, on=True):
    return dict(position_mm=[x,0,z],direction=direction,stroke_id=stroke,
                group_id=group,spray_on=on)


def geometry(*squares):
    return np.concatenate(squares),np.concatenate([
        np.array([[0,1,2],[0,2,3]])+4*i for i in range(len(squares))])


def run(vertices, faces, records, excluded=None, **kw):
    return analyse(vertices,faces,np.zeros(len(faces),dtype=bool) if excluded is None else excluded,
                   records,{},1.,5.,50.,50.,kw.pop("cancel",Event()),**kw)


class NumericalTests(unittest.TestCase):
    def test_equal_area_quadrature_preserves_area_and_bounds(self):
        v,f=geometry(square(0,0,10),square(100,0,20))
        p,ids,w,cross,areas=_triangle_samples(v,f,np.ones(len(f),bool),5.,Event(),100000)
        np.testing.assert_allclose(np.bincount(ids,weights=w),areas)
        self.assertTrue(np.all(np.isfinite(p)))
        np.testing.assert_allclose(w.sum(),2000.)
        for i in range(len(f)):
            self.assertTrue(np.all(p[ids==i,0]>=v[f[i],0].min()))
            self.assertTrue(np.all(p[ids==i,0]<=v[f[i],0].max()))

    def test_group_boundary_and_off_marker_are_never_interpolated(self):
        poses=route_samples([record(0),record(10),record(30,stroke=-1,on=False),
                             record(100,stroke=2,group=2),record(110,stroke=2,group=2)],5.)
        self.assertEqual([p[0][0] for p in poses],[0,5,10,100,105,110])

    def test_rotation_subdivision_and_ambiguous_opposite_axes(self):
        poses=route_samples([record(),record(direction=(0,-1,0))],5.)
        self.assertGreaterEqual(len(poses),19)
        np.testing.assert_allclose([np.linalg.norm(direction) for _,direction in poses],1.)
        with self.assertRaisesRegex(ValueError,"Opposite"):
            route_samples([record(),record(direction=(0,0,1))],5.)

    def test_uncovered_area_never_rounds_to_full_coverage(self):
        r=CoverageResult(np.array([.999999]),100.,99.9999,100,1,1,.1)
        self.assertEqual(r.percent_text,"99.99%")

    def test_budget_and_cancel_fail_closed(self):
        v,f=geometry(square())
        with self.assertRaisesRegex(ValueError,"budget"):
            run(v,f,[record()],sample_budget=1)
        with self.assertRaisesRegex(ValueError,"No classified"):
            run(v,f,[record()],excluded=[True,True])
        cancel=Event()
        cancel.set()
        with self.assertRaises(CoverageCancelled):
            run(v,f,[record()],cancel=cancel)


@unittest.skipUnless(VTK,"VTK is required for actual geometry regression tests")
class RealGeometryTests(unittest.TestCase):
    def test_flat_surface_complete_and_overlap_not_double_counted(self):
        v,f=geometry(square())
        result=run(v,f,[record(),record()])
        self.assertFalse(result.blocked)
        self.assertEqual(result.percent_text,"100.00%")
        self.assertAlmostEqual(result.covered_area_mm2,400.)
        np.testing.assert_allclose(result.face_fraction,1.)

    def test_unequal_target_area_weighted_not_face_count(self):
        v,f=geometry(square(0,0,10),square(100,0,20))
        result=run(v,f,[record()])
        self.assertAlmostEqual(result.percent,20.)
        self.assertAlmostEqual(result.target_area_mm2,2000.)

    def test_excluded_surface_occludes_and_is_not_in_denominator(self):
        v,f=geometry(square(0,0,10),square(0,25,15))
        result=run(v,f,[record()],excluded=[False,False,True,True])
        self.assertFalse(result.blocked)
        self.assertEqual(result.percent,0.)
        self.assertAlmostEqual(result.target_area_mm2,400.)

    def test_back_face_without_line_of_sight_is_not_covered(self):
        v,f=geometry(square())
        result=run(v,f[:,::-1],[record()])
        self.assertEqual(result.percent,0.)

    def test_gun_collision_halts_and_does_not_credit_blocked_pose(self):
        v,f=geometry(square())
        result=run(v,f,[record(z=-1.,direction=(0,0,-1))])
        self.assertTrue(result.blocked)
        self.assertEqual(result.processed,0)
        self.assertEqual(result.percent,0.)

    def test_gap_between_strokes_does_not_paint(self):
        v,f=geometry(square(0),square(60),square(120))
        result=run(v,f,[record(0),record(120,stroke=2,group=2)])
        self.assertAlmostEqual(result.percent,200/3)
        np.testing.assert_allclose(result.face_fraction,[1,1,0,0,1,1])

    def test_worker_reports_final_result_without_gui_thread(self):
        v,f=geometry(square())
        job=CoverageJob(vertices=v,faces=f,excluded=np.zeros(len(f),bool),
                        records=[record()],profile={},source_mm_factor=1.,
                        spacing_mm=5.,cone_deg=50.,standoff_mm=50.)
        job.thread.join(10)
        self.assertFalse(job.thread.is_alive())
        kind,result=job.poll()
        self.assertEqual(kind,"done")
        self.assertEqual(result.percent_text,"100.00%")


if __name__ == "__main__":
    unittest.main()
