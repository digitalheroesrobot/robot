"""Headless AT3 simulated scene/AT2 contracts; no ROS or motion commands."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import uuid
from types import SimpleNamespace as M

import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"openarmx-painting-robot"))
from core.trajectory_x_search import archive_positions, complete_result, ordered_groups, search
from AT3_Scene import (rigid, validate_mesh, check_product, Session, FRAME, MESH_ID,
                       JOINTS, OFFLINE_PUBLISHERS, runtime_kind, check_offline_models, parameter_fingerprint)


def result(n,x,good=True):
    ids=list(range(1,n+1))
    return dict(input_count=n,pass_count=n,fail_count=0,unprocessed_count=0,
        results=[dict(index=i,status="PASS") for i in range(n)],stopped=False,
        painting_plan_error=None if good else "Dynamic limit",
        painting_plan=dict(robot="robot1",status="JOINT_GEOMETRY_ONLY",world_x_m=x,
            sections=[dict(section=1,source_rows=ids,poses=[[0]*7]*n,segments=[dict(kind="paint")])]),
        fixed_x_dynamics=dict(sections=[dict(section=1,source_rows=ids,
            status="PREFLIGHT_PASSED" if good else "GEOMETRY_ONLY",reason=None if good else "Dynamic limit",timing={"duration_s":1.})]))


class ParameterFingerprintTests(unittest.TestCase):
    class Parameter:
        def __init__(self, scalar, array=(), string=""):
            self.double_value = scalar
            self.double_array_value = list(array)
            self.string_value = string

        def get_fields_and_field_types(self):
            return {"double_value": "double", "double_array_value": "sequence<double>",
                    "string_value": "string"}

    def test_nonfinite_ros_parameters_are_deterministic_and_distinct(self):
        values = [self.Parameter(float("inf"), [1., float("-inf"), float("nan")])]
        digest = parameter_fingerprint(["robot_description_planning.limit"], values)
        self.assertEqual(len(digest), 64)
        self.assertEqual(digest, parameter_fingerprint(
            ["robot_description_planning.limit"], copy.deepcopy(values)))
        for value in (-float("inf"), float("nan"), 0., 100.):
            changed = [self.Parameter(value, [1., float("-inf"), float("nan")])]
            self.assertNotEqual(digest, parameter_fingerprint(
                ["robot_description_planning.limit"], changed))
        changed = [self.Parameter(float("inf"), [1., float("inf"), float("nan")])]
        self.assertNotEqual(digest, parameter_fingerprint(
            ["robot_description_planning.limit"], changed))

    def test_finite_parameters_keep_existing_fingerprint(self):
        import hashlib
        from openarmx_validated_painting import _scene_fields
        names = ["a", "b"]
        values = [self.Parameter(1.25, [0., 2.]), self.Parameter(0., string="Infinity")]
        original = json.dumps(list(zip(names, map(_scene_fields, values))),
                              sort_keys=True, separators=(",", ":"), allow_nan=False)
        self.assertEqual(parameter_fingerprint(names, values),
                         hashlib.sha256(original.encode()).hexdigest())

    def test_incomplete_parameter_snapshot_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            parameter_fingerprint(["a", "b"], [self.Parameter(float("inf"))])


class Scene:
    def __init__(self,*args):
        self.base=args[-1].copy(); self.placed=[]; self.restored=False
    def __enter__(self): return self
    def place(self,t): self.placed.append(t.copy())
    def verify(self): pass
    def __exit__(self,*_): self.restored=True


class SearchTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.id=uuid.uuid4().hex
        self.product=np.eye(4); self.product[:3,3]=[.59,.2,.3]
        self.robot=np.eye(4); self.robot[:3,:3]=Rotation.from_euler("z",.5).as_matrix()
        self.base=np.linalg.inv(self.robot)@self.product
        self.axis=self.robot[:3,:3].T@np.array([1.,0.,0.])
        self.context=dict(world_product=self.product,world_robot=self.robot,cad_sha256="cad",
            profile={"standoff_mm":50.},spacing=20.,tilt=10.,
            motion={"workspace_x_min_m":.2,"workspace_x_max_m":.9},directory=self.tmp.name,
            vertices_m=np.array([[0,0,0],[1,0,0],[0,1,0]]),faces=np.array([[0,1,2]]))
        self.records=[dict(group_id=g,stroke_id=g,surface_group_id=g,surface_id=g,
            _standard_world_x_candidate_archive_id=self.id,nozzle_point_product=[i,0,0])
            for g in (1,2) for i in range(3)]
        self.archive=dict(schema_version=1,status="GEOMETRIC_CANDIDATES_ONLY",robot="robot1",
            archive_id=self.id,cad_sha256="cad",world_product_m=self.product.tolist(),
            world_robot_m=self.robot.tolist(),profile={"standoff_mm":50.},waypoint_spacing_mm=20.,
            geometry_tilt_deg=10.,search=dict(min_x_m=.2,max_x_m=.9),
            groups={str(g):dict(surface_ids=[g],retained_waypoint_count=3,positions_m=[.5,.6,.8],
                count=3,status="FULL_SAMPLE_COVERAGE_AND_RETENTION",source_route_unchanged=True) for g in (1,2)})
        self.write_archive()
        self.scene=Scene(None,None,None,self.base)
    def write_archive(self):
        (Path(self.tmp.name)/(self.id+".json")).write_text(json.dumps(self.archive))
    def run_search(self,analyse,event=None):
        return search(self.records,np.eye(4),"mm",ROOT/"reachability",
            robot_product_transform=self.base,product_world_x_m=.59,world_x_robot_direction=self.axis,
            search_context=self.context,robot_name="robot1",fixed_x_filter=True,
            fixed_x_paint_speed_mm_s=150.,analyse=analyse,scene_factory=lambda *a:self.scene,stop_event=event)
    def test_robot3_stationary_identity(self):
        from core.trajectory_x_search import complete_result
        r=result(3,.59,True)
        self.assertTrue(complete_result(r,3,.59))
        self.assertFalse(complete_result(r,3,.59,robot_name="robot3"))
        r["painting_plan"].update(robot="robot3",frame="openarmx_robot3_body_link0",
            joint_names=[f"openarmx_robot3_left_joint{i}" for i in range(1,8)])
        self.assertTrue(complete_result(r,3,.59,robot_name="robot3"))
        self.assertFalse(complete_result(r,3,.59))
        r["painting_plan"]["joint_names"].reverse()
        self.assertFalse(complete_result(r,3,.59,robot_name="robot3"))

    def test_confirmed_x_at2_and_at3_independent_scene(self):
        from core.confirmed_world_x import FIELD
        for row in self.records:
            row[FIELD]=.5 if row["group_id"]==1 else .8
        calls=[]
        def analyse(rows,*args,**kw):
            x=kw["product_world_x_m"]; g=rows[0]["group_id"]
            calls.append((g,x))
            expected=self.product.copy(); expected[0,3]=x
            np.testing.assert_allclose(self.robot@kw["robot_product_transform"],expected,atol=1e-12)
            return result(len(rows),x,g==1 or x==.6)
        kwargs=dict(robot_product_transform=self.base,product_world_x_m=.59,
                    world_x_robot_direction=self.axis,search_context=self.context,
                    robot_name="robot1",fixed_x_filter=True,analyse=analyse,
                    scene_factory=lambda *a:self.scene)
        r=search(self.records,np.eye(4),"mm",ROOT/"reachability",confirmed_only=True,**kwargs)
        self.assertEqual(calls,[(1,.5),(2,.8)])
        self.assertEqual([g["selected_x_m"] for g in r["groups"]],[.5,None])
        self.assertTrue(self.scene.restored)
        calls.clear()
        r=search(self.records,np.eye(4),"mm",ROOT/"reachability",**kwargs)
        self.assertEqual(calls,[(1,.5),(2,.8),(2,.6)])
        self.assertEqual([g["selected_x_m"] for g in r["groups"]],[.5,.6])
        self.assertTrue(self.scene.restored)

    def test_production_confirmed_at2_never_starts_parallel_workers(self):
        from core.confirmed_world_x import FIELD
        for row in self.records:
            row[FIELD]=.5 if row["group_id"]==1 else .8
        calls=[]; logs=[]
        class Primary(Scene):
            def __init__(primary,*args):
                super().__init__(*args)
                primary.runtime_mode="hardware_free"
                self.scene=primary
        def analyse(rows,*args,**kw):
            x=kw["product_world_x_m"]; g=rows[0]["group_id"]
            calls.append((g,x))
            self.assertNotIn("at3_complete_only",kw)
            self.assertEqual(len(self.scene.placed),len(calls))
            expected=self.product.copy(); expected[0,3]=x
            np.testing.assert_allclose(self.robot@self.scene.placed[-1],expected,atol=1e-12)
            answer=result(len(rows),x,g==1)
            for source, item in zip(rows,answer["results"]):
                item.update(product_position_source_units=source["nozzle_point_product"],
                            product_quaternion_xyzw=[0.,0.,0.,1.],group_id=g)
            return answer
        kwargs=dict(robot_product_transform=self.base,product_world_x_m=.59,
                    world_x_robot_direction=self.axis,search_context=self.context,
                    robot_name="robot1",fixed_x_filter=True,confirmed_only=True,
                    retain_jobs=True,progress_callback=logs.append)
        # Exercise the production dispatch, even if legacy environment flags exist.
        with patch("core.trajectory_reachability.analyze_interactive_trajectory",analyse), \
             patch("core.trajectory_x_search.SceneSession",Primary), \
             patch("core.at3_parallel.Pool",side_effect=AssertionError("Unexpected isolated worker")), \
             patch.dict("os.environ",{"OPENARMX_AT2_WORKERS":"4","OPENARMX_AT2_BENCHMARK":"1"}):
            report=search(self.records,np.eye(4),"mm",ROOT/"reachability",**kwargs)
        self.assertEqual(calls,[(1,.5),(2,.8)])
        self.assertEqual([g["selected_x_m"] for g in report["groups"]],[.5,None])
        self.assertIn("validated_job",report["groups"][0])
        self.assertNotIn("validated_job",report["groups"][1])
        self.assertTrue(self.scene.restored)
        self.assertTrue(any("[AT2] Sequential validation" in line for line in logs))

    def test_inconsistent_confirmed_x_blocks_before_analysis(self):
        from core.confirmed_world_x import FIELD
        self.records[0][FIELD]=.5
        with self.assertRaisesRegex(ValueError,"Only some rows"):
            self.run_search(lambda *a,**k:self.fail("unexpected analysis"))
        self.assertTrue(self.scene.restored)

    def test_current_first_then_alternative_independent_group(self):
        calls=[]
        saved=copy.deepcopy(self.records)
        def analyse(rows,*args,**kw):
            x=kw["product_world_x_m"]; g=rows[0]["group_id"]
            calls.append((g,x))
            np.testing.assert_allclose(kw["robot_product_transform"][:3,3],self.base[:3,3]+self.axis*(x-.59))
            self.assertEqual(kw["fixed_x_paint_speed_mm_s"],150.)
            return result(len(rows),x,g==1 or x==.5)
        report=self.run_search(analyse)
        self.assertEqual(calls,[(1,.59),(2,.59),(2,.6),(2,.5)])
        self.assertEqual([g["selected_x_m"] for g in report["groups"]],[.59,.5])
        self.assertEqual(self.records,saved)
        self.assertTrue(self.scene.restored)
        self.assertNotIn("painting_plan",report)
    def test_production_dispatch_ranks_only_after_current_failure(self):
        from test_axial_ik import make_model
        for row in self.records:
            row["quaternion_product_xyzw"]=[0,0,0,1]
        self.scene.ranking_context=lambda:{"robot_description":"fixture","joints":[0]*7}
        calls=[]
        def analyse(rows,*args,**kw):
            self.assertTrue(kw["at3_complete_only"])
            x=kw["product_world_x_m"]; g=rows[0]["group_id"]
            calls.append((g,x))
            return result(len(rows),x,g==1 or x==.8)
        def rank(model,joints,p,r,xs,current,axis,backend,**kw):
            self.assertEqual(xs,[.6,.5,.8])
            return [.8,.5,.6],{"ranked":3}
        with patch("core.trajectory_reachability.analyze_interactive_trajectory",side_effect=analyse),              patch("Axial_IK.AxialIK",return_value=make_model()),              patch("AT3_Ranking.rank_positions",side_effect=rank):
            report=self.run_search(None)
        self.assertEqual(calls,[(1,.59),(2,.59),(2,.8)])
        self.assertEqual(report["groups"][1]["ranking"]["ranked"],3)
        self.assertTrue(self.scene.restored)

    def test_optional_ranking_failure_keeps_original_search_order(self):
        from test_axial_ik import make_model
        for row in self.records:
            row["quaternion_product_xyzw"] = [0, 0, 0, 1]
        self.scene.ranking_context = lambda: {"robot_description": "fixture", "joints": [0]*7}
        calls = []

        def analyse(rows, *args, **kwargs):
            x = kwargs["product_world_x_m"]
            calls.append(x)
            return result(len(rows), x, x == .5)

        with patch("core.trajectory_reachability.analyze_interactive_trajectory", side_effect=analyse), \
             patch("Axial_IK.AxialIK", return_value=make_model()), \
             patch("AT3_Ranking.rank_positions", side_effect=RuntimeError("Unavailable")):
            report = self.run_search(None)
        self.assertEqual(calls, [.59, .6, .5, .59, .6, .5])
        self.assertEqual([g["selected_x_m"] for g in report["groups"]], [.5, .5])
        self.assertTrue(self.scene.restored)

    def test_scene_verification_error_is_not_optional_ranking_failure(self):
        def invalid_scene():
            raise RuntimeError("Scene changed")
        self.scene.ranking_context = invalid_scene
        with patch("core.trajectory_reachability.analyze_interactive_trajectory",
                   side_effect=lambda rows, *a, **k: result(len(rows), k["product_world_x_m"], False)):
            with self.assertRaisesRegex(RuntimeError, "Scene changed"):
                self.run_search(None)
        self.assertTrue(self.scene.restored)

    def test_parallel_winner_requires_primary_confirmation_and_reuses_pool(self):
        from test_axial_ik import make_model
        from test_at3_parallel import context
        from unittest.mock import Mock
        for row in self.records: row["quaternion_product_xyzw"]=[0,0,0,1]
        self.scene.runtime_mode="hardware_free"
        self.scene.ranking_context=lambda:{"robot_description":"fixture","joints":[0]*7}
        self.scene.parallel_context=context
        calls=[]
        def analyse(rows,*args,**kw):
            x=kw["product_world_x_m"];g=rows[0]["group_id"]
            calls.append((g,x))
            return result(len(rows),x,(g==1 and x==.8) or (g==2 and x==.5))
        pool=Mock()
        pool.workers=[object(),object()]
        pool.scan.side_effect=[(.8,[.6,.5],[{"x_m":.8,"passed":True}]),
                               (.8,[.6,.5],[{"x_m":.8,"passed":True}])]
        with patch("core.trajectory_x_search.SceneSession",Scene), \
             patch("core.trajectory_reachability.analyze_interactive_trajectory",side_effect=analyse), \
             patch("Axial_IK.AxialIK",return_value=make_model()), \
             patch("AT3_Ranking.rank_positions",side_effect=lambda *a,**k:(a[4],{})), \
             patch("core.at3_parallel.worker_count",return_value=2), \
             patch("core.at3_parallel.Pool",return_value=pool) as factory:
            report=self.run_search(None)
        self.assertEqual(factory.call_count,1)
        self.assertEqual(pool.scan.call_count,2)
        self.assertEqual(calls,[(1,.59),(1,.8),(2,.59),(2,.8),(2,.6),(2,.5)])
        self.assertEqual([g["selected_x_m"] for g in report["groups"]],[.8,.5])
        pool.close.assert_called_once()
        self.assertTrue(self.scene.restored)

    def test_all_candidates_exhausted(self):
        report=self.run_search(lambda rows,*a,**k:result(len(rows),k["product_world_x_m"],False))
        self.assertTrue(all(len(g["attempts"])==4 and g["selected_x_m"] is None for g in report["groups"]))
    def test_stop_and_exception_restore(self):
        e=threading.Event()
        def stop(rows,*a,**k):
            e.set(); return result(len(rows),k["product_world_x_m"])
        report=self.run_search(stop,e)
        self.assertTrue(report["stopped"]); self.assertTrue(self.scene.restored)
        self.assertIsNone(report["groups"][0]["selected_x_m"])
        self.scene=Scene(None,None,None,self.base)
        def failure(*a,**k): raise RuntimeError("planner failed")
        with self.assertRaisesRegex(RuntimeError,"planner failed"): self.run_search(failure)
        self.assertTrue(self.scene.restored)
    def test_stale_context_and_group_count(self):
        key,rows=next(iter(ordered_groups(self.records).items()))
        ctx={k:v for k,v in self.context.items() if k not in ("vertices_m","faces")}
        self.assertEqual(archive_positions(key,rows,**ctx)[0],[.59,.6,.5,.8])
        self.assertEqual(archive_positions(key,rows[:-1],**ctx)[0],[.59])
        self.archive["cad_sha256"]="other"; self.write_archive()
        self.assertEqual(archive_positions(key,rows,**ctx)[0],[.59])
    def test_pass_only_is_not_certification(self):
        r=result(3,.59)
        self.assertTrue(complete_result(r,3,.59))
        self.assertFalse(complete_result(r,3,.6))
        self.assertFalse(complete_result(r,3,.59,[dict(group_id=1,stroke_id=1),
            dict(group_id=1,stroke_id=1),dict(group_id=2,stroke_id=2)]))
        for edit in (
            lambda v:v.pop("painting_plan"),
            lambda v:v["fixed_x_dynamics"]["sections"][0].update(status="GEOMETRY_ONLY"),
            lambda v:v["painting_plan"]["sections"][0].update(source_rows=[1,3]),
            lambda v:v["results"][1].update(status="FAIL"),
            lambda v:v.update(stopped=True),
            lambda v:v.update(at3_rejected=True),
        ):
            bad=copy.deepcopy(r); edit(bad); self.assertFalse(complete_result(bad,3,.59))


class RuntimeTest(unittest.TestCase):
    def setUp(self):
        self.nodes=[("move_group","/"),*((name,"/") for name in OFFLINE_PUBLISHERS)]
        self.publishers=[(OFFLINE_PUBLISHERS[0],"/")]
        self.description=('<robot name="openarmx"><link name="world"/><link name="'+FRAME+'"/>'
            '<joint name="world_joint" type="fixed"><parent link="world"/><child link="'+FRAME+'"/>'
            '<origin xyz="0 0 0" rpy="0 0 0"/></joint>'
            +''.join(f'<joint name="{j}" type="revolute"/>' for j in JOINTS)+'</robot>')
    def test_normal_hardware_free_launch(self):
        self.assertEqual(runtime_kind(self.nodes,[],[],self.publishers),"hardware_free")
        self.assertIn("world",check_offline_models([self.description]*3))
        self.assertEqual(runtime_kind([("move_group","/"),("controller_manager","/")],
                                      [],[],[]),"fake_hardware")
    def test_no_controller_is_not_enough(self):
        self.assertIsNone(runtime_kind([("move_group","/")],[],[],[]))
        self.assertIsNone(runtime_kind(self.nodes,[],[],self.publishers+[("other","/")]))
        for nodes,services,actions in (
                (self.nodes+[("move_group","/")],[],[]),
                (self.nodes+[("controller_manager","/")],[],[]),
                (self.nodes,[("/other/list_controllers",["controller_manager_msgs/srv/ListControllers"])],[]),
                (self.nodes,[],[("/arm/follow_joint_trajectory",["control_msgs/action/FollowJointTrajectory"])])):
            with self.assertRaises(RuntimeError):
                runtime_kind(nodes,services,actions,self.publishers)
    def test_graph_mode_distinguishes_action_clients_and_servers(self):
        from unittest.mock import Mock
        session=Session.__new__(Session)
        session.node=Mock()
        session.node.get_node_names_and_namespaces.return_value=self.nodes
        session.node.get_publishers_info_by_topic.return_value=[
            M(node_name=self.publishers[0][0],node_namespace="/")]
        session.node.get_service_names_and_types_by_node.return_value=[]
        # The aggregate graph contains a FollowJointTrajectory *client*.
        # It must never be consulted to infer presence of a server.
        aggregate=Mock(return_value=[("/left_joint_trajectory_controller/follow_joint_trajectory",
                                      ["control_msgs/action/FollowJointTrajectory"])])
        server_query=Mock(return_value=[])
        graph=M(get_action_names_and_types=aggregate,
                get_action_server_names_and_types_by_node=server_query)
        with patch.dict(sys.modules,{"rclpy.action.graph":graph}):
            self.assertEqual(session.graph_mode(),"hardware_free")
            aggregate.assert_not_called()
            self.assertEqual(server_query.call_count,len(self.nodes))
            server_query.side_effect=lambda node,name,ns: (
                [("/arm/follow_joint_trajectory",["control_msgs/action/FollowJointTrajectory"])]
                if name=="move_group" else [])
            with self.assertRaisesRegex(RuntimeError,"/arm/follow_joint_trajectory.*server /move_group"):
                session.graph_mode()
            server_query.side_effect=None
            session.node.get_service_names_and_types_by_node.side_effect=lambda name,ns: (
                [("/other/list_controllers",["controller_manager_msgs/srv/ListControllers"])]
                if name=="move_group" else [])
            with self.assertRaisesRegex(RuntimeError,"/other/list_controllers.*server /move_group"):
                session.graph_mode()
    def test_graph_change_during_server_discovery_blocks(self):
        from unittest.mock import Mock
        session=Session.__new__(Session); session.node=Mock()
        session.node.get_node_names_and_namespaces.side_effect=[self.nodes,self.nodes+[("late","/")]]
        session.node.get_service_names_and_types_by_node.return_value=[]
        session.node.get_publishers_info_by_topic.return_value=[]
        graph=M(get_action_server_names_and_types_by_node=Mock(return_value=[]))
        with patch.dict(sys.modules,{"rclpy.action.graph":graph}):
            with self.assertRaisesRegex(RuntimeError,"graph changed"):
                session.graph_mode()

    def test_discovery_retries_nonruntime_graph_churn(self):
        from unittest.mock import Mock
        session=Session.__new__(Session); session.node=Mock()
        stable=self.nodes+[("unrelated_cli","/")]
        session.node.get_node_names_and_namespaces.side_effect=[self.nodes,stable,stable,stable]
        session.node.get_service_names_and_types_by_node.return_value=[]
        session.node.get_publishers_info_by_topic.return_value=[
            M(node_name=self.publishers[0][0],node_namespace="/")]
        query=Mock(return_value=[])
        ros=Mock()
        with patch.dict(sys.modules,{"rclpy":ros,"rclpy.action.graph":M(
                get_action_server_names_and_types_by_node=query)}):
            self.assertEqual(session.discover_graph_mode(),"hardware_free")
            self.assertEqual(query.call_count,len(self.nodes)+len(stable))
            ros.spin_once.assert_called_once()
    
    def test_disappearing_node_query_retries_fresh_snapshot(self):
        from unittest.mock import Mock
        session=Session.__new__(Session); session.node=Mock()
        transient=self.nodes+[("aaa_transient","/")]
        session.node.get_node_names_and_namespaces.side_effect=[transient,self.nodes,self.nodes,self.nodes]
        session.node.get_service_names_and_types_by_node.side_effect=[RuntimeError("node gone")]+[[]]*len(self.nodes)
        session.node.get_publishers_info_by_topic.return_value=[
            M(node_name=self.publishers[0][0],node_namespace="/")]
        ros=Mock()
        with patch.dict(sys.modules,{"rclpy":ros,"rclpy.action.graph":M(
                get_action_server_names_and_types_by_node=Mock(return_value=[]))}):
            self.assertEqual(session.discover_graph_mode(allow_missing=False),"hardware_free")
            ros.spin_once.assert_called_once()

    def test_discovery_never_retries_critical_graph_changes_or_controller_servers(self):
        from unittest.mock import Mock
        for after,actions in (
            (self.nodes+[("controller_manager","/")],[]),
            (self.nodes+[("move_group","/")],[]),
            (self.nodes+[("late","/")],[("/arm/follow_joint_trajectory",
                                         ["control_msgs/action/FollowJointTrajectory"])])):
            session=Session.__new__(Session); session.node=Mock()
            session.node.get_node_names_and_namespaces.side_effect=[self.nodes,after]
            session.node.get_service_names_and_types_by_node.return_value=[]
            session.node.get_publishers_info_by_topic.return_value=[]
            ros=Mock()
            with patch.dict(sys.modules,{"rclpy":ros,"rclpy.action.graph":M(
                    get_action_server_names_and_types_by_node=Mock(return_value=actions))}):
                with self.assertRaises(RuntimeError):
                    session.discover_graph_mode()
                ros.spin_once.assert_not_called()

    def test_discovery_unstable_fails_and_respects_at4_budget(self):
        from unittest.mock import Mock
        from AT3_Scene import GraphDiscoveryChanged
        from AT4_Scene import MovingScene, BudgetExceeded
        session=MovingScene.__new__(MovingScene)
        session.node=Mock()
        session.graph_mode=Mock(side_effect=GraphDiscoveryChanged("changed"))
        session.budget=Mock()
        ros=Mock()
        with patch.dict(sys.modules,{"rclpy":ros}),patch("AT3_Scene.time.monotonic",side_effect=[0.,9.]):
            with self.assertRaisesRegex(RuntimeError,"did not stabilize"):
                session.discover_graph_mode()
        session.budget.check.side_effect=[None,BudgetExceeded("time exhausted")]
        with patch.dict(sys.modules,{"rclpy":ros}):
            with self.assertRaises(BudgetExceeded):
                session.discover_graph_mode()
    
    def test_discovery_does_not_retry_query_error_on_stable_graph(self):
        from unittest.mock import Mock
        session=Session.__new__(Session); session.node=Mock()
        session.node.get_node_names_and_namespaces.return_value=self.nodes
        session.node.get_service_names_and_types_by_node.side_effect=RuntimeError("query failed")
        ros=Mock()
        with patch.dict(sys.modules,{"rclpy":ros,"rclpy.action.graph":M(
                get_action_server_names_and_types_by_node=Mock(return_value=[]))}):
            with self.assertRaisesRegex(RuntimeError,"query failed"):
                session.discover_graph_mode()
            ros.spin_once.assert_not_called()

    def test_mismatched_or_hardware_models_blocked(self):
        hardware=self.description.replace("</robot>","<ros2_control name='real'/></robot>")
        for descriptions in ([hardware]*3,[self.description,self.description,hardware],
                             [self.description.replace(JOINTS[0],"other")]*3):
            with self.assertRaises(RuntimeError):
                check_offline_models(descriptions)
        shifted=self.description.replace('xyz="0 0 0"','xyz="1 0 0"')
        self.assertNotIn("world",check_offline_models([shifted]*3))
    def test_verification_without_controller_service(self):
        from unittest.mock import Mock
        s=Session.__new__(Session)
        s.runtime_mode=None
        s.node=Mock()
        s.graph_mode=Mock(return_value="hardware_free")
        s.read_description=Mock(return_value=self.description)
        s.call=Mock(side_effect=AssertionError("unexpected controller request"))
        with patch.dict(sys.modules,{"controller_manager_msgs.srv":M(ListHardwareComponents=Mock()),
                                     "rclpy":Mock()}):
            s.verify_fake()
            self.assertEqual(s.runtime_mode,"hardware_free")
            self.assertIn("world",s.identity_frames)
            s.call.assert_not_called()
            s.graph_mode.return_value="fake_hardware"
            with self.assertRaisesRegex(RuntimeError,"runtime changed"): s.verify_fake()


class GeometryTest(unittest.TestCase):
    def test_mesh_and_pose_verification(self):
        vertices=np.array([[0.,0.,0.],[1,0,0],[0,1,0]])
        faces=np.array([[0,1,2]])
        pose=M(position=M(x=.5,y=.2,z=.1),orientation=M(x=0.,y=0.,z=0.,w=1.))
        mesh=M(vertices=[M(x=x,y=y,z=z) for x,y,z in vertices],triangles=[M(vertex_indices=[0,1,2])])
        obj=M(header=M(frame_id=FRAME),meshes=[mesh],mesh_poses=[pose],primitives=[],planes=[])
        t=np.eye(4); t[:3,3]=[.5,.2,.1]
        check_product(obj,vertices,faces,t)
        with self.assertRaises(RuntimeError): check_product(obj,vertices,faces,np.eye(4))
        obj.header.frame_id="world"
        with self.assertRaises(RuntimeError): check_product(obj,vertices,faces,t)
        check_product(obj,vertices,faces,t,(FRAME,"world"))
        obj.header.frame_id=FRAME
        with self.assertRaises(ValueError): validate_mesh(vertices,np.array([[0,0,1]]))
        t[0,0]=2.
        with self.assertRaises(ValueError): rigid(t)
    def test_scene_place_and_restore_actual_transaction_methods(self):
        from unittest.mock import Mock
        vertices=np.array([[0.,0.,0.],[1,0,0],[0,1,0]])
        faces=np.array([[0,1,2]])
        class Obj:
            ADD=0; REMOVE=1
            def __init__(self):
                self.header=M(frame_id=FRAME); self.id=MESH_ID; self.operation=0
        def make(t):
            obj=Obj()
            mesh=M(vertices=[M(x=x,y=y,z=z) for x,y,z in vertices],
                   triangles=[M(vertex_indices=[0,1,2])])
            obj.meshes=[mesh]; obj.primitives=[]; obj.planes=[]
            obj.mesh_poses=[M(position=M(x=t[0,3],y=t[1,3],z=t[2,3]),
                orientation=M(x=0.,y=0.,z=0.,w=1.))]
            return obj
        for existing in (False,True):
            s=Session.__new__(Session)
            s.vertices=vertices; s.faces=faces; s.base=np.eye(4)
            s.original_product=make(s.base) if existing else None
            s.target=None; s.dirty=False
            live=M(world=M(collision_objects=[s.original_product] if existing else []))
            s.verify_fake=Mock(); s.read=lambda:live
            s.check_background=Mock(); s.build=make
            def apply(o):
                live.world.collision_objects=[] if o.operation==Obj.REMOVE else [o]
            s.apply=apply
            target=np.eye(4); target[0,3]=.3
            with patch.dict(sys.modules,{"moveit_msgs.msg":M(CollisionObject=Obj)}):
                s.place(target)
                self.assertTrue(s.dirty)
                s.restore()
                self.assertFalse(s.dirty)
                if existing:
                    check_product(live.world.collision_objects[0],vertices,faces,s.base)
                else:
                    self.assertFalse(live.world.collision_objects)
    def test_exemptions_fail_closed(self):
        scene=M(allowed_collision_matrix=M(default_entry_values=[True],entry_names=[]))
        with self.assertRaisesRegex(RuntimeError,"exemptions"): Session.fingerprint(scene)


if __name__=="__main__": unittest.main()

