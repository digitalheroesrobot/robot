"""Offline fixed-X regression tests; no live robot, scene or controller."""
import dataclasses
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from Fixed_X_Analysis import (outside_geometry, geometry_diagnostics, format_geometry_rejection, split_geometry, run_fixed_x,
    GEOMETRY_STATUS, UNSOLVED_STATUS, ISOLATED_STATUS)
from Waypoint_Alternatives import SurfaceConstraint

@dataclasses.dataclass
class Target:
    row_index: int
    x: float
    y: float = 0.
    z: float = 0.
    qx: float = 0.
    qy: float = 0.
    qz: float = 0.
    qw: float = 1.
    group_id: str = "7"

class Stopped(Exception): pass

class Node:
    def __init__(self, fail=None):
        self.world_x_context = SimpleNamespace(current_x=.59)
        self.conveyor_settings = None
        self.standoff_bounds = {}
        self.alternative_constraints = {}
        self.attempts = []
        self.logs = []
        self.fail = fail or (lambda ts: False)
    def check_stop(self): pass
    def save_checkpoint(self): pass
    def current_state(self): return 0
    def get_logger(self): return SimpleNamespace(info=self.logs.append)
    def load_axial_model(self):
        return SimpleNamespace(chain=[(np.zeros(3),np.eye(3),0,None),
                                     (np.array([1.,0,0]),np.eye(3),None,None)])
    def fast_stroke(self, state, targets):
        self.attempts.append((state,[t.row_index for t in targets]))
        return (targets[-1].row_index,[],[0]*len(targets)) if not self.fail(targets) else None
    def constant_roll_stroke(self,*args): return None
    axial_stroke = standoff_stroke = graph_stroke = surface_alternative_stroke = constant_roll_stroke
    def recommend_world_x(self,*args): raise AssertionError("X must not move")
    def record_stroke(self, targets, result, method):
        for t in targets:
            row = dict(row_index=t.row_index,group_id=t.group_id,result="PASS" if result else "FAIL",path_status=method)
            self.report_rows.append(row)
            self.reachability_rows.append(dict(row))
    def make_markers(self,*args): pass

class GeometryTests(TestCase):
    def test_geometric_outside_and_inside(self):
        reach=(np.zeros(3),1.,0.)
        self.assertTrue(outside_geometry(Target(1,1.1),reach,{},{}))
        self.assertFalse(outside_geometry(Target(1,.99),reach,{},{}))
        self.assertFalse(outside_geometry(Target(1,1.0005),reach,{},{}))
    def test_rejection_details_include_actual_margin_and_advance(self):
        d=geometry_diagnostics(Target(3,0,z=-1.05),(np.zeros(3),1.,0.),
                               {3:.02},{})
        self.assertTrue(d["outside"])
        self.assertAlmostEqual(d["axial_min_distance_mm"],1030.)
        self.assertAlmostEqual(d["axial_limit_mm"],1001.)
        self.assertAlmostEqual(d["excess_lower_bound_mm"],29.)
        self.assertAlmostEqual(d["max_advance_mm"],20.)
        self.assertIn("waypoint 3",format_geometry_rejection(d))
        self.assertIn("29.000 mm",format_geometry_rejection(d))

    def test_tilt_rejection_reports_both_bounds(self):
        d=geometry_diagnostics(Target(3,1.2),(np.zeros(3),1.,0.),{},
                               {3:SurfaceConstraint((0,0,.05),.05,.05,"PICKED_SURFACE")})
        self.assertTrue(d["outside"])
        self.assertGreater(d["alternative_min_distance_mm"],d["alternative_limit_mm"])
        self.assertEqual(d["max_tilt_deg"],10.)
        self.assertIn("tilt",format_geometry_rejection(d))

    def test_standoff_budget_prevents_false_removal(self):
        reach=(np.zeros(3),1.,0.)
        target=Target(1,0.,z=-1.02)
        self.assertTrue(outside_geometry(target,reach,{},{}))
        self.assertFalse(outside_geometry(target,reach,{1:.03},{}))
    def test_tilt_prevents_false_removal_but_no_hole_tilt(self):
        reach=(np.zeros(3),1.,0.)
        target=Target(1,1.005)
        constraint=SurfaceConstraint((0,0,.05),.05,.05,"PICKED_SURFACE")
        self.assertFalse(outside_geometry(target,reach,{}, {1:constraint}))
        self.assertTrue(outside_geometry(target,reach,{}, {}))
    def test_wrist_offset_and_nonzero_shoulder(self):
        reach=(np.array([.2,0,0]),.5,.2)
        self.assertFalse(outside_geometry(Target(1,.2,z=.69),reach,{},{}))
        self.assertTrue(outside_geometry(Target(1,.2,z=.75),reach,{},{}))
    def test_split_preserves_original_order(self):
        targets=[Target(i,x) for i,x in enumerate([.2,.3,2.,2.,.4,.5],1)]
        sections=list(split_geometry(targets,lambda t:t.x>1.))
        self.assertEqual([(f,[t.row_index for t in ts]) for f,ts in sections],
                         [(False,[1,2]),(True,[3,4]),(False,[5,6])])

class BackendTests(TestCase):
    def test_removes_proven_geometry_and_plans_separate_runs(self):
        node=Node()
        ts=[Target(i,x) for i,x in enumerate([.2,.3,2.,.4,.5],1)]
        self.assertFalse(run_fixed_x(node,[ts],Stopped))
        self.assertEqual(node.attempts,[(0,[1,2]),(2,[4,5])])
        self.assertEqual([r["group_id"] for r in node.report_rows],["1","1","2","3","3"])
        self.assertEqual(node.report_rows[2]["path_status"],GEOMETRY_STATUS)
        self.assertEqual(node.world_x_context.current_x,.59)
        self.assertTrue(any("[GEOMETRY REJECT]" in line and "waypoint 3" in line
                            for line in node.logs))
    def test_complete_analysis_persists_rejection_proof(self):
        import tempfile,json
        node=Node()
        with tempfile.TemporaryDirectory() as tmp:
            node.args=SimpleNamespace(report_csv=str(Path(tmp)/"report.csv"))
            run_fixed_x(node,[[Target(1,.2),Target(2,.3),Target(3,2.)]],Stopped)
            data=json.loads(Path(node.args.report_csv+".geometry.json").read_text())
            self.assertEqual(list(data),["3"])
            self.assertTrue(data["3"]["outside"])
            self.assertAlmostEqual(data["3"]["excess_lower_bound_mm"],999.)

    def test_local_failure_subdivides_and_reports_unsolved(self):
        node=Node(lambda ts:any(t.row_index==3 for t in ts))
        ts=[Target(i,.2) for i in range(1,5)]
        self.assertFalse(run_fixed_x(node,[ts],Stopped))
        self.assertEqual([r["result"] for r in node.report_rows],["PASS","PASS","FAIL","FAIL"])
        self.assertEqual(node.report_rows[-1]["path_status"],UNSOLVED_STATUS)
        self.assertEqual(node.attempts,[(0,[1,2,3,4]),(0,[1,2]),(2,[3,4])])
    def test_isolated_point_not_claimed_as_painting_stroke(self):
        node=Node()
        self.assertFalse(run_fixed_x(node,[[Target(1,2),Target(2,.2)]],Stopped))
        self.assertEqual(node.report_rows[1]["path_status"],ISOLATED_STATUS)
        self.assertFalse(node.attempts)
    def test_no_conveyor_mode(self):
        node=Node()
        node.conveyor_settings=(.15,.005)
        with self.assertRaises(ValueError):
            run_fixed_x(node,[[Target(1,.2),Target(2,.2)]],Stopped)
    def test_stop_before_rows(self):
        node=Node()
        def stop(): raise Stopped
        node.check_stop=stop
        self.assertFalse(run_fixed_x(node,[[Target(1,.2),Target(2,.2)]],Stopped))
        self.assertEqual(node.report_rows,[])

path=Path(__file__).resolve().parents[1]/"openarmx-painting-robot/core/fixed_x_route.py"
spec=importlib.util.spec_from_file_location("fixed_x_route",path)
editor=importlib.util.module_from_spec(spec)
spec.loader.exec_module(editor)

class EditorTests(TestCase):
    def test_filter_final_failures_and_preserve_separation(self):
        records=[dict(group_id=7,stroke_id=3,pose=i,_control_group_id=7) for i in range(6)]
        outcomes=[("PASS","OK",1),("PASS","OK",1),("FAIL",GEOMETRY_STATUS,2),
                  ("PASS","OK",3),("PASS","OK",3),("FAIL",UNSOLVED_STATUS,4)]
        results=[dict(index=i, status=s,path_status=p,group_id=g,corrected=i==0)
                 for i,(s,p,g) in enumerate(outcomes)]
        filtered,groups,removed,unresolved=editor.filter_fixed_x_route(records,results)
        self.assertEqual(removed,[3])
        self.assertEqual(unresolved,[6])
        self.assertEqual([r["pose"] for r in filtered],[0,1,3,4,5])
        self.assertEqual([r["group_id"] for r in filtered],[1,1,3,3,3])
        self.assertEqual([r["stroke_id"] for r in filtered],[0,0,2,2,2])
        self.assertEqual(filtered[-1]["_reachability_status"],"UNRESOLVED")
        self.assertEqual(groups[7]["corrected"],1)
        self.assertEqual(groups[7]["passed"],4)
        self.assertEqual(groups[7]["removed"],1)
        self.assertEqual(groups[7]["unresolved"],1)
        self.assertTrue(all("_control_group_id" not in r for r in filtered))
        self.assertEqual(len(records),6)
    def test_unsolved_middle_and_isolated_rows_retained_with_neighbors(self):
        statuses=[("PASS","OK",1),("PASS","OK",1),
                  ("FAIL",UNSOLVED_STATUS,2),("FAIL",ISOLATED_STATUS,3),
                  ("PASS","OK",4),("PASS","OK",4)]
        records=[dict(group_id=1,stroke_id=0,pose=i) for i in range(len(statuses))]
        results=[dict(index=i,status=status,path_status=reason,group_id=gid,corrected=False)
                 for i,(status,reason,gid) in enumerate(statuses)]
        filtered,groups,removed,unresolved=editor.filter_fixed_x_route(records,results)
        self.assertEqual([r["pose"] for r in filtered],list(range(6)))
        self.assertEqual([r["group_id"] for r in filtered],[1]*6)
        self.assertEqual([filtered[i]["_reachability_status"] for i in (2,3)],["UNRESOLVED"]*2)
        self.assertEqual((removed,unresolved),([],[3,4]))
        self.assertEqual(groups[1]["unresolved"],2)

    def test_all_unsolved_preserves_entire_route(self):
        records=[dict(group_id=1,stroke_id=0)]*2
        results=[dict(index=i,group_id=1,status="FAIL",path_status=UNSOLVED_STATUS,corrected=False)
                 for i in range(2)]
        filtered,groups,removed,unresolved=editor.filter_fixed_x_route(records,results)
        self.assertEqual(len(filtered),2)
        self.assertTrue(all(r["_reachability_status"]=="UNRESOLVED" for r in filtered))
        self.assertEqual(removed,[])
        self.assertEqual(unresolved,[1,2])
        self.assertEqual(groups[1]["passed"],0)

    def test_completed_independent_sections_are_not_merged(self):
        records=[dict(group_id=1,stroke_id=0)]*4
        results=[dict(index=i,group_id=g,status="PASS",path_status="OK",corrected=False)
                 for i,g in enumerate([1,1,2,2])]
        filtered,groups,removed,unresolved=editor.filter_fixed_x_route(records,results)
        self.assertEqual([r["group_id"] for r in filtered],[1,1,2,2])
        self.assertEqual(unresolved,[])

    def test_unknown_reason_cannot_delete_route(self):
        records=[dict(group_id=1,stroke_id=0)]
        results=[dict(index=0,group_id=1,status="FAIL",path_status="TIMEOUT_OR_TRANSPORT_ERROR",corrected=False)]
        with self.assertRaises(ValueError):
            editor.filter_fixed_x_route(records,results)
        self.assertEqual(len(records),1)

    def test_incomplete_report_is_not_applied(self):
        with self.assertRaises(ValueError): editor.filter_fixed_x_route([{}],[])
    def test_reused_section_rejected(self):
        records=[dict(group_id=1,stroke_id=0)]*3
        results=[dict(index=i,group_id=g,status="PASS",path_status="OK",corrected=False)
                 for i,g in enumerate([1,2,1])]
        with self.assertRaises(ValueError): editor.filter_fixed_x_route(records,results)


class BridgeTests(TestCase):
    def test_nearest_validated_sample_uses_corrected_pose_and_group(self):
        path=Path(__file__).resolve().parents[1]/"openarmx-painting-robot/core/trajectory_reachability.py"
        spec=importlib.util.spec_from_file_location("fixed_bridge_nearest",path)
        bridge=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)
        rows=[dict(result="FAIL",original_x=0.,original_y=0.,original_z=0.),
              dict(result="PASS",selected_x=.01,selected_y=0.,selected_z=0.),
              dict(result="PASS",selected_x=.025,selected_y=0.,selected_z=0.)]
        records=[dict(group_id=g) for g in (1,2,1)]
        nearest=bridge.nearest_validated_waypoints(rows,records)[0]
        self.assertEqual(nearest["row"],2)
        self.assertAlmostEqual(nearest["distance_mm"],10.)
        self.assertEqual(nearest["same_group"]["row"],3)
        self.assertAlmostEqual(nearest["same_group"]["distance_mm"],25.)
        self.assertIsNone(bridge.nearest_validated_waypoints(rows[:1],records[:1])[0])

    def test_fixed_flag_and_stationary_metadata(self):
        import csv
        import tempfile
        from World_X_Search import context_from_rows
        path=Path(__file__).resolve().parents[1]/"openarmx-painting-robot/core/trajectory_reachability.py"
        spec=importlib.util.spec_from_file_location("fixed_bridge",path)
        bridge=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)
        records=[dict(nozzle_point_product=[0,0,0],surface_point_product=[0,0,50],
                      quaternion_product_xyzw=[0,0,0,1],group_id=1) for _ in range(2)]
        class Captured(Exception): pass
        def capture(command, **kwargs):
            self.assertIn("--fixed-x-filter",command)
            with open(command[command.index("--input-csv")+1]) as stream:
                rows=list(csv.DictReader(stream))
            self.assertAlmostEqual(context_from_rows(rows).current_x,.59)
            self.assertNotIn("conveyor_paint_speed_m_s",rows[0])
            self.assertEqual(float(rows[0]["max_standoff_advance_m"]),0.)
            raise Captured
        with tempfile.TemporaryDirectory() as tmp:
            for file in ("Main.py","Config.py","Cartesian_Analysis.py"):
                (Path(tmp)/file).touch()
            kwargs=dict(robot_product_transform=np.eye(4),working_distance_mm=50,
                        product_world_x_m=.59,world_x_robot_direction=[1.,0.,0.],fixed_x_filter=True)
            with patch.object(bridge.subprocess,"Popen",side_effect=capture) as process:
                with self.assertRaises(Captured):
                    bridge.analyze_interactive_trajectory(records,np.eye(4),"mm",tmp,**kwargs)
                with self.assertRaises(ValueError):
                    bridge.analyze_interactive_trajectory(records,np.eye(4),"mm",tmp,
                                                          **kwargs,conveyor_paint_speed_mm_s=150)
                self.assertEqual(process.call_count,1)

class HoleMethodRegressionTests(TestCase):
    @staticmethod
    def bridge():
        path=Path(__file__).resolve().parents[1]/"openarmx-painting-robot/core/trajectory_reachability.py"
        spec=importlib.util.spec_from_file_location("hole_bridge",path)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    @staticmethod
    def record(gap, group=1, **metadata):
        return dict(nozzle_point_product=[0,0,0],surface_point_product=[0,0,gap],
                    quaternion_product_xyzw=[0,0,0,1],group_id=group,**metadata)

    def test_insertion_plane_provenance_recognized_in_fixed_x_only(self):
        bridge=self.bridge()
        record=self.record(1.678, surface_point_source="HOLE_INSERTION_PLANE", _hole_route=False)
        self.assertTrue(bridge._is_fixed_x_hole_record(record,np.zeros(3),.001))
        self.assertFalse(bridge._is_hole_record(record,np.zeros(3),.001))
        self.assertEqual(bridge.fixed_x_hole_review([record],"mm"),{})

    def test_review_does_not_infer_hole_from_short_gap(self):
        bridge=self.bridge()
        records=[self.record(50) for _ in range(117)]+[self.record(1.678,2),
            self.record(0,2,_hole_route=True),self.record(0,3,face_index=4)]
        self.assertEqual(bridge.fixed_x_hole_review(records,"mm"),{2:[(118,1.678)],3:[(120,0.)]})
        self.assertFalse(bridge._is_fixed_x_hole_record(records[117],np.zeros(3),.001))
        self.assertNotIn("_hole_route",records[117])

    def test_metadata_reaches_backend_and_surface_floor_remains(self):
        import csv
        import tempfile
        from Standoff_Search import distance_bounds
        from Waypoint_Alternatives import constraints_from_rows
        bridge=self.bridge()
        records=[self.record(50) for _ in range(117)]+[
            self.record(1.678,2,surface_point_source="HOLE_INSERTION_PLANE")]
        class Captured(Exception): pass
        def capture(command, **kwargs):
            with open(command[command.index("--input-csv")+1]) as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual(rows[116]["route_method"],"SURFACE")
            self.assertEqual(rows[117]["route_method"],"HOLE")
            self.assertEqual(rows[117]["recorded_standoff_m"],"")
            self.assertEqual(float(rows[117]["max_standoff_advance_m"]),0.)
            self.assertEqual(distance_bounds(rows)[118],0.)
            self.assertNotIn(118,constraints_from_rows(rows,distance_bounds(rows)))
            raise Captured
        with tempfile.TemporaryDirectory() as tmp:
            for file in ("Main.py","Config.py","Cartesian_Analysis.py"):
                (Path(tmp)/file).touch()
            kwargs=dict(robot_product_transform=np.eye(4),working_distance_mm=50,
                        product_world_x_m=.59,world_x_robot_direction=[1.,0.,0.])
            with patch.object(bridge.subprocess,"Popen",side_effect=capture) as process:
                with self.assertRaises(Captured):
                    bridge.analyze_interactive_trajectory(records,np.eye(4),"mm",tmp,
                            **kwargs,fixed_x_filter=True)
                with self.assertRaisesRegex(ValueError,r"Waypoint 118: recorded surface gap 1\.678"):
                    bridge.analyze_interactive_trajectory(records,np.eye(4),"mm",tmp,**kwargs)
                records[-1]=self.record(1.678,2)
                with self.assertRaisesRegex(ValueError,r"Waypoint 118: recorded surface gap 1\.678"):
                    bridge.analyze_interactive_trajectory(records,np.eye(4),"mm",tmp,
                            **kwargs,fixed_x_filter=True)
                self.assertEqual(process.call_count,1)

class BalancedRecoveryTests(TestCase):
    def test_long_failed_prefix_does_not_starve_suffix(self):
        node=Node(lambda ts: any(t.row_index<=32 for t in ts))
        ts=[Target(i,.2) for i in range(1,229)]
        self.assertFalse(run_fixed_x(node,[ts],Stopped))
        self.assertEqual([r["row_index"] for r in node.report_rows],list(range(1,229)))
        self.assertEqual(node.report_rows[-1]["result"],"PASS")
        self.assertEqual([r["path_status"] for r in node.report_rows[:32]].count(GEOMETRY_STATUS),0)
        self.assertTrue(any(a[-1]==228 and len(a)<=16 for _,a in node.attempts))

    def test_three_waypoint_failure_not_artificially_split_into_singleton(self):
        node=Node(lambda ts:True)
        self.assertFalse(run_fixed_x(node,[[Target(i,.2) for i in range(1,4)]],Stopped))
        self.assertTrue(all(r["path_status"]==UNSOLVED_STATUS for r in node.report_rows))

class ExpandedTiltScopeTests(TestCase):
    def test_expanded_geometric_envelope_only_when_explicit(self):
        target=Target(1,1.05)
        c={1:SurfaceConstraint((0,0,.05),.05,.05,"PICKED_SURFACE")}
        reach=(np.zeros(3),1.,0.)
        # Larger tilt is still a conservative envelope, never a successful IK proof.
        d10=geometry_diagnostics(target,reach,{},c)
        d40=geometry_diagnostics(target,reach,{},c,40.)
        self.assertEqual(d10["max_tilt_deg"],10.)
        self.assertEqual(d40["max_tilt_deg"],40.)
        self.assertGreater(d40["alternative_limit_mm"],d10["alternative_limit_mm"])
    def test_non_fixed_route_cannot_enable_expanded_tilt(self):
        bridge=HoleMethodRegressionTests.bridge()
        records=[HoleMethodRegressionTests.record(50) for _ in range(2)]
        with self.assertRaisesRegex(ValueError,"fixed-X analysis only"):
            bridge.analyze_interactive_trajectory(records,np.eye(4),"mm","/tmp",fixed_x_max_tilt_deg=45.)

    def test_expanded_continuation_runs_require_live_validation(self):
        node=Node(lambda ts: len(ts)>2 or any(t.row_index==9 for t in ts))
        node.args=SimpleNamespace(fixed_x_max_tilt_deg=45.)
        ts=[Target(i,.2) for i in range(1,21)]
        node.fixed_x_recovery_runs=lambda current,targets: [(targets[:8],["candidate 1"]),
            (targets[8:9],None),(targets[9:],["candidate 2"])]
        validations=[]
        def validate(current,proposal):
            validations.append((current,proposal))
            if proposal==["candidate 1"]:
                return (8,[],[0]*8,"SURFACE_ALTERNATIVE_GRAPH_SAMPLED_COMPLETE")
            return None
        node.validate_fixed_x_recovery_run=validate
        self.assertFalse(run_fixed_x(node,[ts],Stopped))
        self.assertEqual(validations,[(0,["candidate 1"]),(8,["candidate 2"])])
        self.assertEqual([r["row_index"] for r in node.report_rows],list(range(1,21)))
        self.assertEqual(node.report_rows[8]["path_status"],ISOLATED_STATUS)
        self.assertTrue(all(r["path_status"]!=GEOMETRY_STATUS for r in node.report_rows))


    def test_failed_whole_partition_does_not_repeat_identical_full_search(self):
        node=Node(lambda ts: len(ts)>16)
        node.args=SimpleNamespace(fixed_x_max_tilt_deg=45.)
        ts=[Target(i,.2) for i in range(1,33)]
        node.fixed_x_recovery_runs=lambda current,targets: [(targets,None)]
        self.assertTrue(run_fixed_x(node,[ts],Stopped))
        self.assertEqual(sum(len(rows)==32 for _,rows in node.attempts),1)
        self.assertEqual([r["row_index"] for r in node.report_rows],list(range(1,33)))
        self.assertTrue(all(r["result"]=="PASS" for r in node.report_rows))
        self.assertTrue(any("[FIXED X TIMING]" in log for log in node.logs))

class FixedXDynamicsIntegrationTests(TestCase):
    def test_dynamics_failure_does_not_remove_waypoints_or_export_stale_plan(self):
        import tempfile,json
        node=Node()
        with tempfile.TemporaryDirectory() as tmp:
            report=Path(tmp)/"report.csv"
            node.args=SimpleNamespace(report_csv=str(report),fixed_x_paint_speed_mm_s=150.)
            node.fixed_x_dynamics=lambda current,targets,result,method:(result,method,"acceleration infeasible")
            candidate=Path(str(report)+".painting-plan.json")
            candidate.write_text("stale")
            with patch("Painting_Plan.capture_section",return_value={"section":1}):
                self.assertTrue(run_fixed_x(node,[[Target(1,.2),Target(2,.3)]],Stopped))
            self.assertFalse(candidate.exists())
            self.assertEqual([r["result"] for r in node.report_rows],["PASS","PASS"])
            data=json.loads(Path(str(report)+".dynamics.json").read_text())
            self.assertEqual(data["speed_mm_s"],150.)
            self.assertEqual(data["sections"][0]["status"],"GEOMETRY_ONLY")
            self.assertEqual(data["joint_candidate_error"],"acceleration infeasible")
