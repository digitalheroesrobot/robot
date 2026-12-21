"""Headless regression for static candidate ranking and process revalidation."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from Standard_Static_X import ranked_positions, choose_trial
from core.standard_static_review import review_trials


def group(x=0.):
    return dict(world_x_m=x,reference_x_m=0.,coverage_curve=[
        [-1.,100.,100.,100.,True],[0.,100.,100.,100.,True],
        [1.,100.,100.,100.,True],[2.,80.,80.,80.,False]])


def stroke(gid):
    return dict(surface_group_id=gid,patch_id=gid,pattern="linear",points=[
        dict(nozzle=np.array([x,0.,0.]),surface=np.array([x,0.,50.]),
             normal=np.array([0.,0.,-1.]),quat=np.array([0.,0.,0.,1.]),face=0)
        for x in (0.,10.)])


def trial(x,indices,finished=True):
    return dict(x=x,finished=finished,strokes=[
        dict(stroke_index=i,method="CARTESIAN_COMPLETE",poses=[
            [0.,0.,0.,0.,0.,0.,1.],[10.,0.,0.,0.,0.,0.,1.]])
        for i in indices])


class TestStaticX(unittest.TestCase):
    def test_diverse_search_starts_with_geometric_winner(self):
        self.assertEqual(ranked_positions(group()),[0.,-1.,1.,2.])
        self.assertEqual(ranked_positions(group(1.))[0],1.)
    def test_actual_area_not_geometric_best(self):
        original=[stroke(1),stroke(1),stroke(2)]
        groups={"1":group(),"2":group()}
        data={"1":[trial(0.,[0]),trial(-1.,[0,1])],"2":[trial(1.,[2],False)]}
        def evaluate(gid,strokes):
            n=len(strokes)
            return dict(after_percent=100. if n==2 else 42.,all_samples_covered=n==2,
                        blocked_stroke_indices=[])
        chosen,traces=review_trials(original,groups,data,spacing=10,footprint=20,
                                    evaluate=evaluate,cancel=lambda:None)
        self.assertEqual(chosen["1"]["x"],-1.)
        self.assertEqual(chosen["2"]["x"],1.)
        self.assertFalse(traces["2"][0]["finished"])
        self.assertEqual(chosen["1"]["strokes"][0]["recommended_world_x_m"],-1.)
        self.assertNotIn("recommended_world_x_m",original[0])
    def test_process_rejection_discards_connected_chain(self):
        chosen,traces=review_trials([stroke(1),stroke(1)],{"1":group()},
            {"1":[trial(0.,[0,1]),trial(1.,[])]},spacing=10,footprint=20,
            evaluate=lambda *a:dict(after_percent=100.,all_samples_covered=True,blocked_stroke_indices=[0]),
            cancel=lambda:None)
        self.assertEqual(chosen,{})
        self.assertIsNone(traces["1"][0]["coverage_percent"])
        self.assertEqual(traces["1"][1]["coverage_percent"],0.)
        self.assertEqual(len(traces["1"]),2)  # other X positions remain untested
    def test_invalid_group_provenance_or_x_rejected(self):
        for data in ({"1":[trial(0.,[0])]},{"1":[trial(9.,[])]}):
            with self.assertRaises(ValueError):
                review_trials([stroke(2)],{"1":group()},data,spacing=10,footprint=20,
                    evaluate=lambda *a:None,cancel=lambda:None)
    def test_no_pose_correction_without_process_recheck(self):
        chosen,traces=review_trials([stroke(1)],{"1":group()},{"1":[]},
            spacing=10,footprint=20,evaluate=lambda *a:self.fail("unexpected check"),cancel=lambda:None)
        self.assertEqual(chosen,{})
        self.assertEqual(traces,{"1":[]})


if __name__=="__main__":
    unittest.main()
