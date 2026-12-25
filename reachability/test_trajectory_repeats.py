"""Regression tests for pre-IK repeat expansion."""
import unittest
import numpy as np
from core.trajectory_repeats import materialize_repeats, repeat_sections_complete

def route(points, count=3, gid=1):
    return [dict(group_id=gid, stroke_id=gid-1, nozzle_point_product=np.array(p,float),
                 quaternion_product_xyzw=np.array([0.,0.,0.,1.]), spray_on=True,
                 _repeat_count=count, _reachability_status="PASS",
                 surface_point_product=np.array(p,float)) for p in points]

class RepeatTests(unittest.TestCase):
    def test_closed_circle_is_one_ordered_stroke(self):
        theta=np.linspace(0,2*np.pi,105)
        pts=np.column_stack((np.cos(theta),np.sin(theta),np.zeros_like(theta)))
        pts[-1]=pts[0]
        input=route(pts)
        input[-1]["quaternion_product_xyzw"] *= -1
        output, summary=materialize_repeats(input)
        self.assertEqual(summary,{1:(3,313)})
        self.assertEqual({r["stroke_id"] for r in output},{0})
        self.assertEqual({r["_repeat_count"] for r in output},{1})
        actual=np.array([r["nozzle_point_product"] for r in output])
        np.testing.assert_allclose(actual,np.concatenate([pts,pts[1:],pts[1:]]))
        self.assertTrue(np.all(np.linalg.norm(np.diff(actual,axis=0),axis=1)>0))
        self.assertNotIn("_reachability_status",output[0])
        self.assertEqual(input[0]["_repeat_count"],3)
        self.assertEqual(materialize_repeats(output)[1],{})
        # The seam is a normal sample of the same smooth circle, not a
        # reset to the first round's solved joint configuration.
        np.testing.assert_allclose(np.diff(actual,axis=0)[104],pts[1]-pts[0])
    def test_near_closed_keeps_both_seam_endpoints(self):
        theta=np.linspace(0,2*np.pi,105,endpoint=False)
        pts=np.column_stack((np.cos(theta),np.sin(theta),np.zeros_like(theta)))
        output,_=materialize_repeats(route(pts,2))
        self.assertEqual(len(output),210)
        np.testing.assert_array_equal(output[104]["nozzle_point_product"],pts[-1])
        np.testing.assert_array_equal(output[105]["nozzle_point_product"],pts[0])
    def test_open_alternates_and_preserves_group_order(self):
        points=[[0,0,0],[1,0,0],[2,0,0]]
        base=route(points)+route(points,1,2)
        output,summary=materialize_repeats(base)
        self.assertEqual(summary,{1:(3,7)})
        self.assertEqual([r["nozzle_point_product"][0] for r in output[:7]],[0,1,2,1,0,1,2])
        self.assertEqual([r["group_id"] for r in output],[1]*7+[2]*3)
    def test_multi_stroke_repeat_rejected(self):
        input=route([[0,0,0],[1,0,0],[2,0,0]])
        input[-1]["stroke_id"]=9
        with self.assertRaisesRegex(ValueError,"continuous"):
            materialize_repeats(input)
    def test_different_seam_orientation_rejected(self):
        input=route([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,0]])
        input[-1]["quaternion_product_xyzw"]=np.array([1.,0.,0.,0.])
        with self.assertRaisesRegex(ValueError,"orientations"):
            materialize_repeats(input)
    def test_split_or_missing_repeat_rejected(self):
        output,_=materialize_repeats(route([[0,0,0],[1,0,0],[2,0,0]],2))
        self.assertTrue(repeat_sections_complete(output,{"sections":[{"source_rows":[1,2,3,4,5]}]}))
        self.assertFalse(repeat_sections_complete(output,{"sections":[{"source_rows":[1,2,3]},{"source_rows":[4,5]}]}))
        self.assertFalse(repeat_sections_complete(output,None))

    def test_expansion_copies_records(self):
        input=route([[0,0,0],[1,0,0]],2)
        out,_=materialize_repeats(input)
        out[0]["nozzle_point_product"][0]=10
        self.assertEqual(input[0]["nozzle_point_product"][0],0)
        self.assertEqual(out[-1]["nozzle_point_product"][0],0)

if __name__=="__main__":
    unittest.main()
