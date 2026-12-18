"""Regression tests for local replacement, insertion routes and batch CSV import."""
import csv
from dataclasses import replace
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation

from Standoff_Search import distance_bounds
from Waypoint_Alternatives import (SurfaceConstraint, constraints_from_rows,
    pose_geometry, valid_replacement, solve_replacement, alternative_candidate)
from Conveyor_Search import plan_next_valve, search_group, GroupCandidate
from test_conveyor_search import Target, Model
from World_X_Search import WorldXContext

ROOT = Path(__file__).resolve().parents[1]
def load_core(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/"openarmx-painting-robot/core"/(name+".py"))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TiltModel:
    # Independent XYZ and Y-axis tilt, with X restricted so a tilt is required.
    lower=np.array([.003,-.1,-.1,-.2])
    upper=np.array([.1,.1,.1,.2])
    span=upper-lower
    def fk(self,q):
        r=Rotation.from_rotvec([0,q[3],0]).as_matrix()
        jp=np.column_stack([np.eye(3),np.zeros(3)])
        ja=np.zeros((3,4));ja[:,3]=np.cross([0,1,0],r[:,2])
        return q[:3],r,jp,ja
    def solve(self,p,r,seed):
        return None
    def seeds(self,seed,count):
        return [np.asarray(seed)]
    def checked_samples(self,targets,path,stop):
        stop()
        return [(0,0.,path[0][0])]


class ReplacementTests(unittest.TestCase):
    def test_fixed_50mm_tilt_can_recover_pose_at_same_x(self):
        m=TiltModel()
        t=Target(1,0.)
        c=SurfaceConstraint((0.,0.,.05),.05,.05,"PICKED_SURFACE")
        sol=solve_replacement(m,t,c,np.array([.004,0.,0.,-.08]))
        self.assertIsNotNone(sol)
        selected,q,d,error,tilt=sol
        self.assertAlmostEqual(d,.05)
        self.assertGreater(tilt,0)
        self.assertLessEqual(tilt,10.000001)
        self.assertLess(error,.0001)
        surface,original=pose_geometry(t,c)
        self.assertIsNotNone(valid_replacement(m,q,d,surface,original,c))
        self.assertIsNone(valid_replacement(m,q,.049,surface,original,c))
        result=alternative_candidate(m,[t],[0.],q,[1.]*4,{1:c},180.,.3,lambda:None,float("inf"),1)
        self.assertTrue(result[1][0]["replaced"])

    def test_static_surface_success_prioritizes_moving_corrections(self):
        ctx=WorldXContext(.59,(1.,0.,0.))
        target=Target(1,.1)
        m=Model()
        m.surface_corrected_strokes={1}
        candidate=GroupCandidate("1",[1],0.,[0.],[.59],[target],[[.1]],[0.])
        with patch("Conveyor_Search.search_alternative_group",return_value=(candidate,"ALT")) as alt, \
             patch("Conveyor_Search.exact_geometry_interval",side_effect=AssertionError("should reuse static correction first")):
            got,status=search_group(m,[target],ctx,[.1],0.,.15,.005,[1.],
                                    alternative_constraints={1:object()})
        self.assertIs(got,candidate)
        self.assertEqual(status,"ALT")
        self.assertLessEqual(alt.call_args.kwargs["budget_s"],18.)

    def test_hole_does_not_exempt_surface_rows(self):
        hole={"route_method":"HOLE","working_distance_mm":"75","recorded_standoff_m":"0",
              "max_standoff_advance_m":".1","surface_tool_z_m":"0"}
        self.assertEqual(distance_bounds([hole]),{1:0.})
        self.assertEqual(constraints_from_rows([hole],{1:0.}),{})
        with self.assertRaises(ValueError):
            distance_bounds([{**hole,"route_method":"SURFACE"}])
        b=load_core("trajectory_reachability")
        self.assertTrue(b._is_hole_record({"_hole_route":True},np.zeros(3),.001))
        self.assertTrue(b._is_hole_record({"face_index":-1,"surface_point_product":[0,0,0]},np.zeros(3),.001))
        self.assertFalse(b._is_hole_record({"face_index":3,"surface_point_product":[0,0,0]},np.zeros(3),.001))
        self.assertFalse(b._is_hole_record({"face_index":-1,"surface_point_product":[0,0,1]},np.zeros(3),.001))

    def test_fixed_current_entry_replacement_precedes_upstream(self):
        ctx=WorldXContext(.59,(1.,0.,0.))
        target=Target(1,.1)
        candidate=GroupCandidate("1",[1],0.,[0.],[.59],[target],[[.1]],[0.])
        with patch("Conveyor_Search.schedule_groups",return_value=([],[["1",1,1,"FAILED"]])) as exact, \
             patch("Conveyor_Search.extend_with_alternatives",return_value=([candidate],[])) as local:
            g,f,x,mode=plan_next_valve(Model(),[[target]],ctx,[.1],.15,.005,[1.],
                alternative_constraints={1:object()})
        self.assertEqual((f,x,mode),([],.59,"CURRENT_X"))
        exact.assert_called_once()
        local.assert_called_once()

    def test_local_correction_precedes_more_distant_launch(self):
        ctx=WorldXContext(.59,(1.,0.,0.))
        target=Target(1,.095)
        candidate=GroupCandidate("1",[1],0.,[0.],[.59],[target],[[.095]],[0.])
        with patch("Conveyor_Search.search_alternative_group",return_value=(candidate,"ALT")) as alt:
            got,status=search_group(Model(),[target],ctx,[.095],0.,.15,.005,[1.],
                alternative_constraints={1:object()},seed_count=1)
        self.assertIs(got,candidate)
        self.assertTrue(alt.call_args.kwargs["preferred_only"])

    def test_rejected_surface_replacement_retries_at_same_x(self):
        from Conveyor_Search import search_alternative_group
        targets=[Target(1,.1),Target(2,.11)]
        ctx=WorldXContext(.59,(1.,0.,0.))
        attempts=[]
        def alternatives(model,shifted,*args):
            for roll in (0.,45.):
                q=Rotation.from_euler("z",roll,degrees=True).as_quat()
                yield [(replace(t,qz=q[2],qw=q[3]),np.array([.1]),.05,0.,0.)
                       for t in shifted],[{"roll_deg":roll} for t in shifted]
        def validator(candidate,*args):
            attempts.append(candidate.world_x_m[0])
            return dict(passed=candidate.rolls[0]==45.,reason="REPLAY_CARTESIAN_INCOMPLETE")
        with patch("Waypoint_Alternatives.replacement_geometry_interval",return_value=(0.,.02)), \
             patch("Waypoint_Alternatives.alternative_candidates",side_effect=alternatives):
            group,status=search_alternative_group(Model(),targets,ctx,[.1],0.,.15,.005,[1.],
                {1:object(),2:object()},candidate_validator=validator)
        self.assertEqual(attempts,[.59,.59])
        self.assertEqual(group.row_indices,[1,2])
        self.assertEqual(group.rolls,[45.,45.])

    def test_batch_import_remaps_ids_and_preserves_hole_flag(self):
        m=load_core("trajectory_csv_import")
        with TemporaryDirectory() as tmp:
            files=[Path(tmp)/name for name in ("circle.csv","hole.csv","line.csv")]
            for file in files:
                with file.open("w",newline="") as stream:
                    writer=csv.writer(stream);writer.writerow(m.FIELDS)
                    for group in (1,1,3):
                        writer.writerow([0,0,0,0,0,0,0,1,group])
            rows=m.read_route_files(files,{files[1]}, {files[0]:50.,files[2]:50.})
            self.assertEqual([r["group_id"] for r in rows],["1","1","2","3","3","4","5","5","6"])
            self.assertEqual([r["_hole_route"] for r in rows],[False]*3+[True]*3+[False]*3)
            self.assertEqual(rows[0]["_recorded_mm"],50.)
            self.assertNotIn("_recorded_mm",rows[3])
            # A group that appears again after a later group is invalid.
            with files[0].open("a") as stream:
                stream.write("0,0,0,0,0,0,0,1,1\n")
            with self.assertRaises(ValueError):
                m.read_route_files(files)
