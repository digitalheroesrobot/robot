"""Surface proposal contracts; fake IK engine exercises graph and admission offline."""
from dataclasses import dataclass
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from CuRobo_Surface import pose_grid,search_surface
from CuRobo_Surface_Admission import surface_context,selected_surface,try_surface_proposal
from Waypoint_Alternatives import SurfaceConstraint,axial_roll_deg
from test_at3_curobo import fixture

@dataclass
class Target:
    row_index:int;group_id:str;x:float;y:float;z:float;qx:float;qy:float;qz:float;qw:float

def tilted_fixture(n=3):
    desc,model=fixture();start=np.array([-.2,-.5,.2,.7,.1,.1,.2])
    path=np.array([start+np.array([v,0,0,0,0,0,0]) for v in np.linspace(0,.002,n)])
    targets=[];constraints={}
    for i,q in enumerate(path,1):
        p,r,*_=model.fk(q);hit=p+.05*r[:,2]
        nominal=r@Rotation.from_euler("x",22.5,degrees=True).as_matrix()
        xyz=hit-.05*nominal[:,2]
        targets.append(Target(i,"1",*xyz,*Rotation.from_matrix(nominal).as_quat()))
        constraints[i]=SurfaceConstraint((0.,0.,.05),.05,.05,"PICKED_SURFACE")
    node=NS(axial_model=model,alternative_constraints=constraints,
        args=NS(fixed_x_max_tilt_deg=45.,orientation_limit_deg=180.),
        MAX_CARTESIAN_JUMP_RAD=np.deg2rad(15),check_stop=lambda:None,get_logger=Mock())
    return desc,node,targets,path,start

class SurfaceTests(unittest.TestCase):
    def test_grid_preserves_hit_and_limits(self):
        hit=np.array([.21,.32,.4]);r=Rotation.from_euler("xyz",[20,30,40],degrees=True).as_matrix()
        for stage in (0,1):
            grid=pose_grid(hit,r,.05,.07,45,[0,45,-45,90],stage)
            for p,rot,d,roll,tilt in grid:
                np.testing.assert_allclose(p+d*rot[:,2],hit,atol=1e-12)
                self.assertTrue(.05<=d<=.07)
                self.assertLessEqual(np.degrees(np.arccos(np.clip(r[:,2]@rot[:,2],-1,1))),45+1e-7)
                self.assertAlmostEqual(axial_roll_deg(r,rot),roll,places=6)
    def test_frozen_bore_and_missing_constraints(self):
        _,node,targets,_,_=tilted_fixture()
        node.fixed_x_internal_rows={2}
        self.assertIsNone(surface_context(node,targets))
        node.fixed_x_internal_rows=set()
        del node.alternative_constraints[2]
        self.assertIsNone(surface_context(node,targets))
    def test_admission_validates_hit_bounds_and_anchors(self):
        _,node,targets,path,_=tilted_fixture()
        ctx=surface_context(node,targets)
        proposal=dict(joints=path.tolist(),distances=[.05]*3)
        self.assertEqual(len(selected_surface(node,targets,proposal,ctx)),3)
        with self.assertRaises(ValueError):selected_surface(node,targets,dict(proposal,distances=[.049]*3),ctx)
        node.args.fixed_x_max_tilt_deg=10
        with self.assertRaises(ValueError):selected_surface(node,targets,proposal,surface_context(node,targets))
        node.args.fixed_x_max_tilt_deg=45
        ctx=surface_context(node,targets,{2:(targets[1],path[1],.05,0,0)})
        bad=path.copy();bad[1,0]+=.001
        with self.assertRaisesRegex(ValueError,"anchor changed"):
            selected_surface(node,targets,dict(proposal,joints=bad.tolist()),ctx)
    def test_unapproved_standoff_rejected_before_live_checks(self):
        from AT3_Proposal import try_proposal
        _,node,targets,path,_=tilted_fixture()
        node.standoff_bounds={t.row_index:0. for t in targets}
        node.sampled_axial_stroke=Mock()
        hints={str(t.row_index):q.tolist() for t,q in zip(targets,path)}
        self.assertIsNone(try_proposal(node,None,targets,hints,advance=.001))
        node.sampled_axial_stroke.assert_not_called()
    def test_gpu_candidate_must_pass_live_preflight(self):
        _,node,targets,path,_=tilted_fixture()
        ctx=surface_context(node,targets);proposal=dict(joints=path.tolist(),distances=[.05]*3)
        node.sampled_axial_stroke=Mock(return_value=None);node.fixed_x_preflight=Mock()
        self.assertIsNone(try_surface_proposal(node,None,targets,proposal,ctx))
        node.fixed_x_preflight.assert_not_called()
        node.sampled_axial_stroke.return_value=(1,2,[0]*3,"AXIAL")
        node.fixed_x_preflight.return_value=(None,"DYNAMIC","collision")
        self.assertIsNone(try_surface_proposal(node,None,targets,proposal,ctx))
        node.fixed_x_preflight.return_value=((1,2,[0]*3,"DYNAMIC",targets),"DYNAMIC",None)
        with patch("Painting_Plan.capture_section") as cap:
            self.assertIsNotNone(try_surface_proposal(node,None,targets,proposal,ctx));cap.assert_called_once()
    def test_batched_surface_solver_and_frozen_anchor(self):
        _,node,targets,path,start=tilted_fixture()
        ctx=surface_context(node,targets,{2:(targets[1],path[1],.05,0,0)})
        model=node.axial_model
        # Fake GPU returns only exact poses on a genuinely feasible tilted path.
        refs=[model.fk(q)[:2] for q in path]
        def solve(p,r,seeds,seed):
            out=np.zeros((len(p),1,7));ok=np.zeros((len(p),1),bool)
            for j,(xyz,rot) in enumerate(zip(p,r)):
                for k,(x,s) in enumerate(refs):
                    if np.linalg.norm(xyz-x)<1e-8 and np.linalg.norm(rot-s)<1e-8:
                        out[j,0]=path[k];ok[j,0]=True;break
            return out,ok
        engine=NS(solve=Mock(side_effect=solve))
        data=search_surface(engine,dict(**ctx,positions=[[t.x,t.y,t.z] for t in targets],
            rolls=[0.],start=start.tolist(),stage=0))
        self.assertEqual(data["searched_rows"],2)
        self.assertTrue(data["candidates"])
        self.assertEqual(data["candidates"][0]["joints"][1],path[1].tolist())
        self.assertEqual(len(selected_surface(node,targets,data["candidates"][0],ctx)),3)
        # Refinement reuses coarse candidates and never resamples the anchor.
        refined=search_surface(engine,dict(**ctx,positions=[[t.x,t.y,t.z] for t in targets],
            rolls=[0.],start=start.tolist(),stage=1))
        self.assertEqual(refined["searched_rows"],2)
        self.assertTrue(refined["candidates"])
        self.assertEqual(refined["candidates"][0]["joints"][1],path[1].tolist())

if __name__=="__main__":unittest.main()
