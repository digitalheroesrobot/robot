"""Headless regression for static candidate ranking and process revalidation."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from Standard_Static_X import ranked_positions, choose_trial, retained_ranges, bounded, solve_stroke, check_edge, Target, search_kinematic
from core.standard_static_review import review_trials, select_static_routes, corrected_strokes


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

    def test_strict_selection_has_no_geometry_fallback(self):
        groups={"1":group(),"2":group()}
        data={"1":[trial(1.,[0])],"2":[]}
        chosen,traces=review_trials([stroke(1),stroke(2)],groups,data,
            spacing=10,footprint=20,evaluate=lambda *_:dict(after_percent=80.,
                all_samples_covered=False,blocked_stroke_indices=[]),cancel=lambda:None)
        retained,status=select_static_routes(groups,chosen,traces)
        self.assertEqual([s["surface_group_id"] for s in retained],[1])
        self.assertEqual(status,{"robot1":[["STATIC_PATH_VALIDATED"]*2]})
        self.assertEqual(groups["1"]["world_x_m"],1.)
        self.assertIsNone(groups["2"]["world_x_m"])
        self.assertEqual(groups["2"]["geometric_world_x_m"],0.)
    def test_entire_ranked_grid_not_limited_to_eight(self):
        info=dict(world_x_m=0.,reference_x_m=0.,coverage_curve=[
            [float(x),100.,100.,100.,True] for x in range(-15,16)])
        ranked=ranked_positions(info)
        self.assertEqual(ranked[0],0.)
        self.assertEqual(set(ranked),set(range(-15,16)))
        self.assertEqual(len(ranked),31)
    def test_geometry_gap_and_internal_bore(self):
        s=stroke(1); s["points"]*=4
        self.assertEqual(retained_ranges(s,[False,False,True,False,False,False,True,False]),[(0,2),(3,6)])
        s["pattern"]="internal_ring"
        self.assertEqual(retained_ranges(s,[False,False,True,False,False,False,True,False]),[])
        data=trial(0.,[0]); data["strokes"][0].update(point_start=0,point_end=2)
        with self.assertRaises(ValueError):
            corrected_strokes([s],data,"1",10,20)
    def test_corrected_candidate_retains_original_analysis_reference(self):
        from scipy.spatial.transform import Rotation
        from core.standard_drafts import draft_route_records,expand_standard_drafts
        original=stroke(1)
        data=trial(.0,[0])
        tilted=Rotation.from_euler("y",10,degrees=True).as_quat()
        for pose in data["strokes"][0]["poses"]:
            pose[0]+=2.
            pose[3:]=tilted.tolist()
        candidate=corrected_strokes([original],data,"1",10,20)[0]
        self.assertFalse(np.allclose(candidate["points"][0]["quat"],original["points"][0]["quat"]))
        self.assertFalse(np.allclose(candidate["points"][0]["nozzle"],original["points"][0]["nozzle"]))
        rows=draft_route_records([candidate],1.,np.eye(4),150.,10.)
        dense=expand_standard_drafts(rows,1.,np.eye(4),10.)
        self.assertEqual(len(dense),len(original["points"]))
        for row,point in zip(dense,original["points"]):
            np.testing.assert_array_equal(row["nozzle_point_product"],point["nozzle"])
            np.testing.assert_array_equal(row["quaternion_product_xyzw"],point["quat"])
            np.testing.assert_array_equal(row["spray_direction_product"],-point["normal"])
            self.assertEqual(row["_standard_recommended_world_x_m"],0.)
            self.assertNotIn("static_path_method",row)

    def test_total_static_failure_cannot_enable_any_stroke(self):
        groups={"1":group()}
        chosen,traces=review_trials([stroke(1)],groups,{},spacing=10,footprint=20,
            evaluate=lambda *_:self.fail("unexpected process check"),cancel=lambda:None)
        retained,status=select_static_routes(groups,chosen,traces)
        self.assertEqual(retained,[])
        self.assertEqual(status,{"robot1":[]})
        self.assertIsNone(groups["1"]["world_x_m"])

    def test_full_position_limits_intersect_live_overrides(self):
        from benchmark_compute_backend import fixture
        from Painting_Limits import resolve_position_limits
        from types import SimpleNamespace
        class PT:
            PARAMETER_NOT_SET=0; PARAMETER_BOOL=1; PARAMETER_INTEGER=2; PARAMETER_DOUBLE=3
        def unset(): return SimpleNamespace(type=0)
        def number(n): return SimpleNamespace(type=3,double_value=n)
        model,_=fixture()
        values=[unset() for _ in range(21)]
        # Joint 4: explicit model override, not the wider URDF.
        values[9:12]=[SimpleNamespace(type=1,bool_value=True),number(0.),number(1.8)]
        resolve_position_limits(model,values,PT)
        self.assertEqual(model.lower[3],0.)
        self.assertEqual(model.upper[3],1.8)
        self.assertTrue(bounded(model,np.zeros(7)))
        q=np.zeros(7); q[3]=-.000191806
        self.assertFalse(bounded(model,q))
        q[3]=float("nan"); self.assertFalse(bounded(model,q))
        self.assertEqual(model.center[3],.9)
        values[11]=number(-1.)
        with self.assertRaises(ValueError):
            resolve_position_limits(model,values,PT)

    def test_numerical_cartesian_witness_without_ros(self):
        from benchmark_compute_backend import fixture
        from scipy.spatial.transform import Rotation
        from Compute_Backend import ComputeBackend
        model,_=fixture()
        start=np.array([.2,-.3,.15,.2,-.1,.25,.1])
        targets=[]
        for i,q in enumerate(np.linspace(start,start+.025,10)):
            p,r,*_=model.fk(q)
            targets.append(Target(i,"0",*p,*Rotation.from_matrix(r).as_quat(),"1"))
        result=solve_stroke(model,targets,start,ComputeBackend("cpu",log=lambda _:None),lambda:None)
        self.assertIsNotNone(result)
        poses,joints,method=result
        self.assertEqual(method,"KINEMATIC_CARTESIAN")
        self.assertEqual(len(joints),len(targets))
        self.assertTrue(all(bounded(model,q) for q in joints))
        for a,b,qa,qb in zip(poses,poses[1:],joints,joints[1:]):
            self.assertTrue(check_edge(model,a,b,qa,qb,lambda:None))
        invalid=joints[1].copy(); invalid[3]=model.upper[3]+1e-8
        self.assertFalse(check_edge(model,poses[0],poses[1],joints[0],invalid,lambda:None))

    def test_search_uses_numerical_witness_and_stops_at_full_nominal_coverage(self):
        from benchmark_compute_backend import fixture
        from scipy.spatial.transform import Rotation
        from Compute_Backend import ComputeBackend
        model,_=fixture()
        s=stroke(1); s["points"]=[]
        for q in np.linspace(np.zeros(7),np.full(7,.015),4):
            p,r,*_=model.fk(q)
            s["points"].append(dict(nozzle=p*1000,surface=(p+.05*r[:,2])*1000,
                normal=-r[:,2],quat=Rotation.from_matrix(r).as_quat(),face=0))
        groups={"1":dict(world_x_m=0.,reference_x_m=0.,coverage_curve=[[0.,100.,100.,100.,True],
               [.01,100.,100.,100.,True]])}
        messages=[]
        result=search_kinematic(model,[s],np.eye(4),np.eye(4),groups,10.,
            ComputeBackend("cpu",log=lambda _:None),messages.append,budget_s=10.)
        self.assertEqual(len(result["1"]),1)
        self.assertEqual(len(result["1"][0]["strokes"]),1)
        self.assertTrue(any("full position bounds checked" in m for m in messages))


if __name__=="__main__":
    unittest.main()
