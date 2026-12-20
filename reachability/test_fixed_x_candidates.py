"""Dynamics-aware selection, cache identity and mandatory live preflight."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from Fixed_X_Candidates import choose_certified, cache_key, read_cache, write_cache, cached_candidate, remember
from Fixed_X_Analysis import run_fixed_x
from Waypoint_Alternatives import confirmed_nominal_constraints
import test_fixed_x_analysis as fixtures
import test_fixed_x_endpoint as endpoint


def result(method,final=2):
    return (final,[],[0.,0.],method)


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.node=fixtures.Node()
        self.node.args=SimpleNamespace(fixed_x_paint_speed_mm_s=150.)
        self.ts=[fixtures.Target(1,.2),fixtures.Target(2,.205)]

    def test_first_pass_never_searches_alternatives(self):
        good=result("FAST")
        self.node.fixed_x_dynamics=lambda s,t,r,m:(r,m,None)
        def proposals():
            yield good,"FAST"
            self.fail("Fast path already certified")
        self.assertEqual(choose_certified(self.node,0,self.ts,proposals(),{}),(good,"FAST",None))

    def test_geometry_failed_dynamics_tries_later_candidate(self):
        bad=result("FAST")
        good=result("ALT")
        self.node.fixed_x_dynamics=lambda s,t,r,m:(r,m,"acceleration" if m=="FAST" else None)
        self.node.fixed_x_preflight=lambda s,t,r,m:(r,m,None)
        self.assertEqual(choose_certified(self.node,0,self.ts,[(bad,"FAST"),(good,"ALT")],{}),(good,"ALT",None))

    def test_all_fail_preserve_first_result_and_reason(self):
        bad=result("FAST")
        self.node.fixed_x_dynamics=lambda s,t,r,m:(r,m,"first" if m=="FAST" else "other")
        self.node.fixed_x_preflight=lambda s,t,r,m:(r,m,"collision")
        self.node._fixed_x_timing_profile={"stale":1}
        self.assertEqual(choose_certified(self.node,0,self.ts,[(bad,"FAST"),(result("ALT"),"ALT")],{}),(bad,"FAST","first"))
        self.assertIsNone(self.node._fixed_x_timing_profile)

    def test_alternatives_bounded_and_expensive_retry_once(self):
        full=[];strict=[]
        self.node.fixed_x_dynamics=lambda s,t,r,m:(full.append(m) or r,m,"bad")
        self.node.fixed_x_preflight=lambda s,t,r,m:(strict.append(m) or r,m,"bad")
        choose_certified(self.node,0,self.ts,[(result(str(i)),str(i)) for i in range(10)],{})
        self.assertEqual(full,["0","1"])
        self.assertEqual(strict,["1","2","3"])

    def test_timeout_keeps_first_geometry(self):
        bad=result("FAST")
        self.node.fixed_x_dynamics=lambda s,t,r,m:(r,m,"bad")
        def proposals():
            yield bad,"FAST"
            raise TimeoutError("later search")
        self.assertEqual(choose_certified(self.node,0,self.ts,proposals(),{}),(bad,"FAST","bad"))

    def test_cancel_propagates(self):
        def stop(): raise fixtures.Stopped()
        self.node.check_stop=stop
        with self.assertRaises(fixtures.Stopped):
            choose_certified(self.node,0,self.ts,[(result("FAST"),"FAST")],{})

    def test_backend_records_winning_candidate_only(self):
        self.node.fast_stroke=lambda s,t:result("FAST")
        self.node.constant_roll_stroke=lambda s,t:result("ALT")
        self.node.fixed_x_dynamics=lambda s,t,r,m:(r,m,"acceleration" if m=="FAST" else None)
        self.node.fixed_x_preflight=lambda s,t,r,m:(r,m,None)
        self.assertTrue(run_fixed_x(self.node,[self.ts],fixtures.Stopped))
        self.assertEqual([r["path_status"] for r in self.node.report_rows],["ALT","ALT"])

    def test_failed_validation_not_reported_pass(self):
        self.node.fixed_x_dynamics=lambda s,t,r,m:(r,m,"acceleration")
        with tempfile.TemporaryDirectory() as tmp:
            self.node.args.report_csv=str(Path(tmp)/"report.csv")
            with patch("Painting_Plan.capture_section",return_value={"section":1}):
                run_fixed_x(self.node,[self.ts],fixtures.Stopped)
            data=json.loads(Path(self.node.args.report_csv+".dynamics.json").read_text())
            self.assertEqual(data["sections"][0]["status"],"GEOMETRY_ONLY")
            self.assertEqual(data["joint_candidate_error"],"acceleration")


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.model=endpoint.Model()
        self.model.names=[str(i) for i in range(7)]
        self.model.chain=[]
        self.ts=[fixtures.Target(i,x) for i,x in enumerate([0.,.005,.01],1)]
        for t in self.ts:t.t=str(t.row_index)
        self.node=fixtures.Node()
        self.node.args=SimpleNamespace(frame="base",fixed_x_paint_speed_mm_s=150.,
                fixed_x_max_tilt_deg=45.,orientation_limit_deg=180.,
                fixed_x_velocity_scale=1.,fixed_x_acceleration_scale=1.)
        self.node.alternative_constraints=confirmed_nominal_constraints(self.ts,50)
        self.node._fixed_x_live_limits=(self.model,np.ones(7),np.full(7,10.),np.full(7,np.inf))
        self.q=np.zeros((3,7));self.q[:,0]=[0.,.005,.01]
        self.poses=np.column_stack((self.q[:,:3],np.zeros((3,3)),np.ones(3)))
        self.entry={"poses":self.poses.tolist(),"positions":self.q.tolist()}

    def test_key_changes_with_surface_pose_limits_and_world_x(self):
        key=cache_key(self.node,self.ts)
        self.assertIsNotNone(key)
        self.ts[0].x+=.001
        self.assertNotEqual(key,cache_key(self.node,self.ts))
        self.ts[0].x-=.001
        self.node._fixed_x_live_limits[2][0]=9.
        self.assertNotEqual(key,cache_key(self.node,self.ts))
        self.node._fixed_x_live_limits[2][0]=10.
        self.node.world_x_context.current_x=.6
        self.assertNotEqual(key,cache_key(self.node,self.ts))
        self.node.world_x_context.current_x=.59
        self.node.alternative_constraints.pop(1)
        self.assertIsNone(cache_key(self.node,self.ts))

    def test_editor_passes_private_cache_only_for_adaptive_analysis(self):
        import importlib.util
        import csv
        path=Path(__file__).resolve().parents[1]/"openarmx-painting-robot/core/trajectory_reachability.py"
        spec=importlib.util.spec_from_file_location("cache_bridge",path)
        bridge=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)
        records=[dict(nozzle_point_product=[0,0,0],surface_point_product=[0,0,50],
                      quaternion_product_xyzw=[0,0,0,1],group_id=1) for _ in range(2)]
        cache={"schema":1,"entries":{"key":self.entry}}
        class Captured(Exception):pass
        def capture(command,**kwargs):
            self.assertIn("--fixed-x-candidate-cache",command)
            cache_path=Path(command[command.index("--fixed-x-candidate-cache")+1])
            self.assertEqual(json.loads(cache_path.read_text()),cache)
            with open(command[command.index("--input-csv")+1]) as stream:
                rows=list(csv.DictReader(stream))
            self.assertNotIn("fixed_x_candidate_cache",rows[0])
            raise Captured
        with tempfile.TemporaryDirectory() as tmp:
            for file in ("Main.py","Config.py","Cartesian_Analysis.py"):
                (Path(tmp)/file).touch()
            with patch.object(bridge.subprocess,"Popen",side_effect=capture):
                with self.assertRaises(Captured):
                    bridge.analyze_interactive_trajectory(records,np.eye(4),"mm",tmp,
                        robot_product_transform=np.eye(4),working_distance_mm=50,
                        product_world_x_m=.59,world_x_robot_direction=[1.,0.,0.],fixed_x_filter=True,
                        fixed_x_paint_speed_mm_s=150.,fixed_x_candidate_cache=cache)

    def test_cache_roundtrip_and_corrupt_file(self):
        cache={}
        remember(self.node,self.ts,{"poses":self.entry["poses"],"segments":[{"positions":self.entry["positions"]}]},cache)
        self.assertEqual(len(cache),1)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"cache.json"
            write_cache(p,cache)
            self.assertEqual(read_cache(p),cache)
            p.write_text("invalid")
            self.assertEqual(read_cache(p),{})

    def test_cache_rebuilds_new_live_approach(self):
        current=object()
        reached=[]
        def live(state,poses,path,source_knots=False):
            self.assertIs(state,current)
            self.assertTrue(source_knots)
            reached.append(state)
            return (3,[],[0.,0.,0.])
        self.node.sampled_axial_stroke=live
        candidate=cached_candidate(self.node,current,self.ts,self.entry)
        self.assertEqual(candidate[3],"REUSED_CERTIFIED_COMPLETE")
        self.assertEqual(reached,[current])
        self.node.sampled_axial_stroke=lambda *a,**k:None
        self.assertIsNone(cached_candidate(self.node,current,self.ts,self.entry))

    def test_cache_does_not_bypass_strict_preflight(self):
        cache={cache_key(self.node,self.ts):self.entry}
        candidate=result("REUSED_CERTIFIED_COMPLETE")
        good=result("FAST")
        calls=[]
        self.node.fixed_x_preflight=lambda s,t,r,m:(calls.append(m) or r,m,"collision")
        self.node.fixed_x_dynamics=lambda s,t,r,m:(calls.append(m) or r,m,None)
        with patch("Fixed_X_Candidates.cached_candidate",return_value=candidate):
            chosen=choose_certified(self.node,0,self.ts,[(good,"FAST")],cache)
        self.assertEqual(chosen,(good,"FAST",None))
        self.assertEqual(calls,["REUSED_CERTIFIED_COMPLETE","FAST"])

    def test_valid_cache_skips_geometry_search_only_after_preflight(self):
        cache={cache_key(self.node,self.ts):self.entry}
        candidate=result("REUSED_CERTIFIED_COMPLETE")
        self.node.fixed_x_preflight=lambda s,t,r,m:(r,m,None)
        def proposals():
            self.fail("Certified matching cache should not rerun IK")
            yield None,None
        with patch("Fixed_X_Candidates.cached_candidate",return_value=candidate):
            self.assertEqual(choose_certified(self.node,0,self.ts,proposals(),cache),(candidate,candidate[3],None))


if __name__=="__main__":
    unittest.main()
