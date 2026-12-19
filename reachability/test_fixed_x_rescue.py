import time
import unittest
from unittest.mock import patch
import numpy as np
from Fixed_X_Rescue import fixed_x_candidates
from Waypoint_Alternatives import SurfaceConstraint, pose_geometry, valid_replacement
from test_waypoint_alternatives import TiltModel
from test_conveyor_search import Target

class FixedXRescueTests(unittest.TestCase):
    def test_exact_gap_and_surface_hit_with_tilt(self):
        model=TiltModel()
        targets=[Target(1,0.)]
        constraints={1:SurfaceConstraint((0.,0.,.05),.05,.05,"PICKED_SURFACE")}
        candidates=list(fixed_x_candidates(model,targets,[0.],np.array([.004,0.,0.,-.08]),
            [1.]*4,constraints,180.,.3,lambda:None,time.monotonic()+5.,lambda x:None,seed_count=1))
        self.assertTrue(candidates)
        path,audit=candidates[0]
        self.assertAlmostEqual(path[0][2],.05)
        self.assertGreater(audit[0]["tilt_deg"],0.)
        self.assertLessEqual(audit[0]["tilt_deg"],10.000001)
        surface,rotation=pose_geometry(targets[0],constraints[1])
        self.assertIsNotNone(valid_replacement(model,path[0][1],.05,surface,rotation,constraints[1]))

    def test_explicit_tilt_sampling_recovers_optimizer_miss(self):
        model=TiltModel()
        # Simulate an axial solver which succeeds only for a sampled tilted
        # pose; the numerical optimizer is deliberately unavailable.
        def solve(p,r,seed):
            angle=np.arctan2(r[0,2],r[2,2])
            q=np.r_[p,angle]
            if p[0]>=model.lower[0] and abs(angle)>1e-4:
                return q,0.,0.,0.
        model.solve=solve
        targets=[Target(1,0.)]
        c={1:SurfaceConstraint((0,0,.05),.05,.05,"PICKED_SURFACE")}
        with patch("Fixed_X_Rescue.solve_replacement",return_value=None):
            result=next(fixed_x_candidates(model,targets,[0.],model.lower,[1.]*4,c,
                180.,.3,lambda:None,time.monotonic()+5.,lambda x:None,seed_count=1),None)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result[0][0][2],.05)

    def test_hole_excluded_and_expired_budget_not_geometric_failure(self):
        model=TiltModel()
        targets=[Target(1,0.)]
        args=(model,targets,[0.],model.lower,[1.]*4)
        self.assertEqual(list(fixed_x_candidates(*args,{},180.,.3,lambda:None,
            time.monotonic()+5.,lambda x:None)),[])
        logs=[]
        c={1:SurfaceConstraint((0,0,.05),.05,.05,"PICKED_SURFACE")}
        self.assertEqual(list(fixed_x_candidates(*args,c,180.,.3,lambda:None,
            time.monotonic()-1.,logs.append)),[])
        self.assertTrue(any("budget exhausted" in x for x in logs))

    def test_multiple_complete_joint_branches_are_available_for_live_retry(self):
        class RedundantModel:
            lower=np.array([-1.,-1.,-1.,-1.])
            upper=np.ones(4)
            span=upper-lower
            def seeds(self,seed,count):
                yield np.array([0.,0.,0.,-.5])
                yield np.array([0.,0.,0.,.5])
            def solve(self,p,r,seed):
                return np.r_[p,seed[3]],0.,0.,0.
            def fk(self,q):
                return q[:3],np.eye(3),np.column_stack((np.eye(3),np.zeros(3))),np.zeros((3,4))
            def checked_samples(self,targets,path,stop):
                return [(0,0.,path[0][0])]+[(i,1.,p[0]) for i,p in enumerate(path[1:],1)]
        model=RedundantModel()
        targets=[Target(1,0.),Target(2,.005)]
        c={t.row_index:SurfaceConstraint((0,0,.05),.05,.05,"PICKED_SURFACE") for t in targets}
        with patch("Fixed_X_Rescue.solve_replacement",return_value=None):
            search=fixed_x_candidates(model,targets,[0.,.05],np.zeros(4),[1.]*4,c,
                 180.,.3,lambda:None,time.monotonic()+5.,lambda x:None,beam_width=2)
            first=next(search)
            # Model the caller rejecting the first hypothesis in its live scene.
            second=next(search)
        self.assertNotEqual(first[0][0][1][3],second[0][0][1][3])
        for path,_ in (first,second):
            self.assertEqual(len(path),2)
            self.assertTrue(np.all(np.abs(path[1][1]-path[0][1])<=.05+1e-9))

    def test_expanded_tilt_opt_in_preserves_50_mm_and_rejects_46(self):
        model=TiltModel()
        model.lower=np.array([.033,-.1,-.1,-.8])
        model.upper=np.array([.1,.1,.1,.8])
        model.span=model.upper-model.lower
        t=Target(1,0.)
        c={1:SurfaceConstraint((0.,0.,.05),.05,.05,"PICKED_SURFACE")}
        seed=np.array([.034,0.,0.,-.74])
        args=(model,[t],[0.],seed,[1.]*4,c,180.,.3,lambda:None)
        strict=next(fixed_x_candidates(*args,time.monotonic()+5.,lambda _:None,seed_count=1),None)
        self.assertIsNone(strict)
        still_too_narrow=next(fixed_x_candidates(*args,time.monotonic()+5.,lambda _:None,seed_count=1,tilt_deg=40.),None)
        self.assertIsNone(still_too_narrow)
        wide=next(fixed_x_candidates(*args,time.monotonic()+5.,lambda _:None,seed_count=1,tilt_deg=45.),None)
        self.assertIsNotNone(wide)
        self.assertGreater(wide[1][0]["tilt_deg"],40.)
        self.assertLessEqual(wide[1][0]["tilt_deg"],45.000001)
        self.assertAlmostEqual(wide[0][0][2],.05)
        with self.assertRaises(ValueError):
            list(fixed_x_candidates(*args,time.monotonic()+5.,lambda _:None,tilt_deg=46.))

    def test_partition_keeps_unsolved_rows_and_resumes_after_gap(self):
        from Fixed_X_Rescue import partition_surface_runs
        model=TiltModel()
        model.lower=np.array([.003,-.1,-.1,-.2])
        targets=[Target(i,x) for i,x in enumerate([.01,.011,-.08,.012,.013],1)]
        c={t.row_index:SurfaceConstraint((0,0,.05),.05,.05,"PICKED_SURFACE") for t in targets}
        parts=partition_surface_runs(model,targets,[0.,.1,.2,.3,.4],
            np.array([.01,0.,0.,0.]),[1.]*4,c,180.,.3,lambda:None,lambda _:None,tilt_deg=10.)
        self.assertEqual([(list(t.row_index for t in section),bool(path)) for section,path in parts],
            [([1,2],True),([3],False),([4,5],True)])


    def test_tilted_warm_start_avoids_repeated_exact_axis_ik(self):
        model=TiltModel()
        targets=[Target(1,0.),Target(2,.0002),Target(3,.0004)]
        c={t.row_index:SurfaceConstraint((0,0,.05),.05,.05,"PICKED_SURFACE") for t in targets}
        with patch.object(model,"solve",wraps=model.solve) as exact:
            result=next(fixed_x_candidates(model,targets,[0.,.1,.2],
                np.array([.004,0.,0.,-.08]),[1.]*4,c,180.,.3,lambda:None,
                time.monotonic()+5.,lambda _:None,seed_count=1),None)
            self.assertIsNotNone(result)
            self.assertEqual(len(result[0]),3)
            self.assertEqual(exact.call_count,1)
            self.assertTrue(all(0.<a["tilt_deg"]<=10.000001 for a in result[1]))
            self.assertTrue(all(abs(a["standoff_mm"]-50.)<1e-8 for a in result[1]))

    def test_warm_start_tries_exact_axis_if_constrained_candidate_fails(self):
        from Waypoint_Alternatives import solve_replacement
        model=TiltModel()
        targets=[Target(1,0.),Target(2,.004)]
        c={t.row_index:SurfaceConstraint((0,0,.05),.05,.05,"PICKED_SURFACE") for t in targets}
        initial=np.array([.004,0.,0.,-.08])
        original=solve_replacement(model,targets[0],c[1],initial)
        self.assertIsNotNone(original)
        def exact(p,r,seed):
            if p[0]<model.lower[0]:
                return None
            return np.r_[p,0.],0.,0.,0.
        model.solve=exact
        with patch("Fixed_X_Rescue.solve_replacement",side_effect=[original,None]):
            result=next(fixed_x_candidates(model,targets,[0.,.1],initial,
                [1.]*4,c,180.,.3,lambda:None,time.monotonic()+5.,lambda _:None,
                seed_count=1),None)
        self.assertIsNotNone(result)
        self.assertGreater(result[1][0]["tilt_deg"],0.)
        self.assertAlmostEqual(result[1][1]["tilt_deg"],0.)
