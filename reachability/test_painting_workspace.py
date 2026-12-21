"""Regression tests for the independent workspace scanner."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch, Mock
import importlib.util
import tempfile
import types
import numpy as np

from Painting_Workspace import Target, scan_group, grid, intervals, geometry_envelope, coarse_order, fast_axial_solve, read_ros_service, live_model, JOINTS, BASE, TIP
from test_conveyor_search import Model

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from core.painting_workspace import workspace_request


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.model=Model()
        self.targets=[Target(1,.2,0,0,0,0,0,1,"1"),Target(2,.215,0,0,0,0,0,1,"1")]
        self.kw=dict(reference_x=.59,direction=[1.,0.,0.],speed=.03,paint_speed=.15,
                     spacing=.005,step=.005,x_limits=(.59,.615),budget_s=2.,candidate_budget_s=.1)
    def test_complete_group_speed_and_end_bound(self):
        r=scan_group(self.model,self.targets,[.2],[1.],[1.],**self.kw)
        self.assertAlmostEqual(r["painting_time_s"],.1)
        self.assertAlmostEqual(r["conveyor_travel_m"],.003)
        self.assertAlmostEqual(r["numerical_intervals"][0]["start_x_min"],.59)
        self.assertAlmostEqual(r["numerical_intervals"][0]["start_x_max"],.61)
        self.assertAlmostEqual(r["numerical_intervals"][0]["finish_x_max"],.613)
        self.assertEqual(r["scene_validated_intervals"],[])
        self.assertEqual(r["kinematic_intervals"],r["dynamic_intervals"])
    def test_conveyor_speed_parameter_changes_end(self):
        r=scan_group(self.model,self.targets,[.2],[1.],[1.],**{**self.kw,"speed":.06})
        self.assertAlmostEqual(r["conveyor_travel_m"],.006)
        self.assertAlmostEqual(r["numerical_intervals"][0]["start_x_max"],.605)
    def test_stationary_scan_only_uses_reference_x(self):
        r=scan_group(self.model,self.targets,[.2],[1.],[1.],**(self.kw|{"speed":0.}))
        self.assertEqual(r["conveyor_travel_m"],0.)
        self.assertEqual(r["scan_start_bounds_m"],[.59,.59])
        self.assertEqual([p["x"] for p in r["samples"]],[.59])
        self.assertEqual(r["scene_validated_intervals"],[])
        r=scan_group(self.model,self.targets,[.2],[1.],[1.],**(self.kw|{"speed":0.,"x_limits":(.60,.65)}))
        self.assertEqual(r["status"],"NO_START_IN_SEARCH_RANGE")

    def test_disjoint_intervals_do_not_bridge_failure(self):
        samples=[dict(x=.1,status="KINEMATIC_ONLY",margin=.1),
                 dict(x=.105,status="TIMEOUT"),
                 dict(x=.11,status="KINEMATIC_ONLY",margin=.1)]
        self.assertEqual([r["sample_count"] for r in intervals(samples,"KINEMATIC_ONLY",.03)],[1,1])
    def test_timeout_does_not_pass(self):
        def timeout(*a): raise TimeoutError()
        r=scan_group(self.model,self.targets,[.2],[1.],[1.],**self.kw,candidate_solver=timeout)
        self.assertEqual(r["status"],"SAMPLED_SCAN_INCOMPLETE")
        self.assertFalse(r["numerical_intervals"])
        self.assertFalse(r["kinematic_intervals"])
        self.assertFalse(r["dynamic_intervals"])
    def test_scene_rejection_is_not_a_validated_interval(self):
        r=scan_group(self.model,self.targets,[.2],[1.],[1.],**self.kw,
                     validate_scene=lambda *a:False)
        self.assertFalse(r["scene_validated_intervals"])
        self.assertFalse(r["numerical_intervals"])
    def test_acceleration_screen(self):
        targets=self.targets+[Target(3,.230,0,0,0,0,0,1,"1")]
        def solve(*a):return [(np.array([v]),0.,0.,0.) for v in (.1,.11,.15)]
        r=scan_group(self.model,targets,[.2],[1.],[.1],**self.kw,candidate_solver=solve)
        self.assertTrue(all(s["status"]=="ACCELERATION_SCREEN_REJECTED" for s in r["samples"]))
        self.assertFalse(r["numerical_intervals"])
        self.assertTrue(r["kinematic_intervals"])
        self.assertFalse(r["dynamic_intervals"])
        self.assertTrue(all(s["kinematic_status"]=="KINEMATIC_PASS" for s in r["samples"]))
    def test_velocity_does_not_hide_ik_interval(self):
        def solve(*a): return [(np.array([v]),0.,0.,0.) for v in (.1,.3)]
        r=scan_group(self.model,self.targets,[.2],[.1],[1.],**self.kw,candidate_solver=solve)
        self.assertTrue(r["kinematic_intervals"])
        self.assertFalse(r["dynamic_intervals"])
        self.assertTrue(all(s["dynamic_status"]=="VELOCITY_SCREEN_REJECTED" for s in r["samples"]))
    def test_dynamic_retry_timeout_preserves_kinematic_interval(self):
        targets=self.targets+[Target(3,.230,0,0,0,0,0,1,"1")]
        def candidate(*a,dynamic_only=False):
            if dynamic_only: raise TimeoutError()
            return [(np.array([v]),0.,0.,0.) for v in (.1,.11,.15)], "KINEMATIC_ONLY"
        with patch("Painting_Workspace.workspace_candidate",side_effect=candidate):
            r=scan_group(self.model,targets,[.2],[1.],[.1],**self.kw)
        self.assertTrue(r["kinematic_intervals"])
        self.assertFalse(r["dynamic_intervals"])
        self.assertTrue(r["dynamic_search_incomplete"])
        self.assertTrue(all(s["dynamic_search_status"]=="ALTERNATIVES_TIMEOUT" for s in r["samples"]))
    def test_alternative_dynamic_branch_can_recover_pass(self):
        targets=self.targets+[Target(3,.230,0,0,0,0,0,1,"1")]
        def candidate(*a,dynamic_only=False):
            vals=(.1,.11,.12) if dynamic_only else (.1,.11,.15)
            return [(np.array([v]),0.,0.,0.) for v in vals], "KINEMATIC_ONLY"
        with patch("Painting_Workspace.workspace_candidate",side_effect=candidate):
            r=scan_group(self.model,targets,[.2],[1.],[.1],**self.kw)
        self.assertEqual(r["kinematic_intervals"][0]["sample_count"],r["dynamic_intervals"][0]["sample_count"])
        self.assertFalse(r["dynamic_search_incomplete"])
        self.assertTrue(all(s["dynamic_search_status"]=="ALTERNATIVE_FOUND" for s in r["samples"]))
    def test_level_specific_breaks_in_intervals(self):
        samples=[dict(x=.1,kinematic_status="KINEMATIC_PASS",dynamic_status="DYNAMIC_PASS",margin=.1),
                 dict(x=.105,kinematic_status="KINEMATIC_PASS",dynamic_status="ACCELERATION_SCREEN_REJECTED",margin=.1),
                 dict(x=.11,kinematic_status="KINEMATIC_PASS",dynamic_status="DYNAMIC_PASS",margin=.1)]
        self.assertEqual(len(intervals(samples,"KINEMATIC_PASS",.03,key="kinematic_status")),1)
        self.assertEqual(len(intervals(samples,"DYNAMIC_PASS",.03,key="dynamic_status")),2)
    def test_coarse_order_broad_and_on_original_grid(self):
        points=grid(.27,1.135,.005,.59)
        order=coarse_order(points,.59,.005)
        self.assertAlmostEqual(order[0],.59)
        self.assertLess(len(order),len(points))
        self.assertGreater(max(order[:4])-min(order[:4]),.5)
        self.assertTrue(set(order).issubset(points))
        self.assertEqual(len(set(order)),len(order))

    def test_coarse_pass_does_not_join_failed_fine_samples(self):
        opts={**self.kw,"x_limits":(.59,.705),"step":.005}
        seen=[]
        def solve(model,targets,*a):
            x=targets[0].x-.2+.59
            seen.append(x)
            if round(x,3) in (.59,.69):
                return [(np.array([v]),0.,0.,0.) for v in (.1,.11)]
            return None
        r=scan_group(self.model,self.targets,[.2],[1.],[1.],**opts,candidate_solver=solve)
        self.assertGreater(max(seen[:3])-min(seen[:3]),.08)
        self.assertEqual(len(r["kinematic_intervals"]),2)
        self.assertTrue(all(i["sample_count"]==1 for i in r["kinematic_intervals"]))

    def test_fast_predictor_preserves_original_fk_tolerances(self):
        from test_axial_ik import make_model
        model=make_model()
        q=np.array([-.2,-.5,.2,.7,.1,.1,.2])
        position,rotation,_,_=model.fk(q)
        result=fast_axial_solve(model,position,rotation,q+.002,lambda:None)
        self.assertIsNotNone(result)
        actual,actual_rotation,_,_=model.fk(result[0])
        self.assertLessEqual(np.linalg.norm(actual-position),1e-5)
        self.assertLessEqual(np.linalg.norm(actual_rotation[:,2]-rotation[:,2]),1e-4)
        self.assertTrue(np.all(result[0]>=model.lower) and np.all(result[0]<=model.upper))

    def test_fast_predictor_does_not_accept_unreachable_pose(self):
        from test_axial_ik import make_model
        model=make_model()
        result=fast_axial_solve(model,np.array([10.,10.,10.]),np.eye(3),model.center,lambda:None)
        self.assertIsNone(result)

    def test_grid_aligned_to_current_product_pose(self):
        np.testing.assert_allclose(grid(.58,.60,.005,.59),[.58,.585,.59,.595,.60])
    def test_geometry_envelope_with_speed(self):
        a=geometry_envelope(self.model,self.targets,[0.,.1],np.array([1.,0.,0.]),.03,.59)
        b=geometry_envelope(self.model,self.targets,[0.,.1],np.array([1.,0.,0.]),.06,.59)
        self.assertAlmostEqual(a[1]-b[1],.003)
    def test_bridge_uses_only_drawn_points_and_world_pose(self):
        wr=np.diag([-1.,-1.,1.,1.]); wr[0,3]=.94
        wp=np.eye(4); wp[:3,3]=[.59,.2,.3]
        def rec(i,g): return dict(nozzle_point_product=[i,0,0],quaternion_product_xyzw=[0,0,0,1],
              surface_point_product=[i,0,50],group_id=g)
        records=[rec(0,1),rec(5,1),rec(10,2),rec(15,2)]
        request=workspace_request(records,"mm",wr,wp,dict(workspace_conveyor_speed_mm_s=30,
                 workspace_x_resolution_mm=5),150,5,x_limits=[0,5.1])
        self.assertEqual(request["direction"],[-1.,0.,0.])
        self.assertEqual([len(g) for g in request["groups"]],[2,2])
        self.assertAlmostEqual(request["groups"][0][0]["x"],.35)
        self.assertAlmostEqual(request["groups"][0][1]["x"],.345)
        self.assertEqual(request["x_limits"],[0,5.1])
        self.assertAlmostEqual(request["groups"][0][0]["y"],-.2)
        self.assertAlmostEqual(request["groups"][0][0]["z"],.3)
        self.assertEqual(records[1]["nozzle_point_product"],[5,0,0])
    def test_hole_insertion_plane_accepted_without_standoff_adjustment(self):
        rec=dict(nozzle_point_product=[0,0,0],quaternion_product_xyzw=[0,0,0,1],
                 surface_point_product=[0,0,0],group_id=1,_hole_route=True)
        motion=dict(workspace_conveyor_speed_mm_s=30,workspace_x_resolution_mm=5)
        request=workspace_request([rec,rec],"mm",np.eye(4),np.eye(4),motion,150,5)
        self.assertEqual(len(request["groups"][0]),2)
        with self.assertRaises(ValueError):
            workspace_request([{**rec,"_hole_route":False},rec],"mm",np.eye(4),np.eye(4),motion,150,5)

class WorkspaceServiceTests(unittest.TestCase):
    @staticmethod
    def future(done=True,response=None,error=None):
        f=Mock()
        f.done.return_value=done
        f.exception.return_value=error
        f.result.return_value=response
        return f

    def test_timeout_then_success_cleans_pending_request(self):
        client=Mock()
        client.wait_for_service.return_value=True
        pending=self.future(False)
        response=object()
        client.call_async.side_effect=[pending,self.future(response=response)]
        spin=Mock()
        lines=[]
        result=read_ros_service(client,object(),spin,name="/move_group/get_parameters",
                                 stage="Robot description",timeouts=(10.,20.),log=lines.append)
        self.assertIs(result,response)
        client.remove_pending_request.assert_called_once_with(pending)
        pending.cancel.assert_called_once()
        self.assertEqual([c.kwargs["timeout_sec"] for c in spin.call_args_list],[10.,20.])
        self.assertIn("received",lines[-1])

    def test_persistent_timeout_fails_closed(self):
        client=Mock()
        client.wait_for_service.return_value=True
        client.call_async.side_effect=[self.future(False),self.future(False)]
        with self.assertRaisesRegex(RuntimeError,"Joint acceleration limits failed.*after 2 attempts"):
            read_ros_service(client,object(),Mock(),name="/move_group/get_parameters",
                             stage="Joint acceleration limits",timeouts=(1.,2.),log=lambda _:None)
        self.assertEqual(client.remove_pending_request.call_count,2)

    def test_unavailable_service_does_not_send_request(self):
        client=Mock()
        client.wait_for_service.return_value=False
        with self.assertRaisesRegex(RuntimeError,"service unavailable"):
            read_ros_service(client,object(),Mock(),name="/get_planning_scene",
                             stage="Current state",timeouts=(1.,2.),log=lambda _:None)
        client.call_async.assert_not_called()

    def test_service_exception_retries(self):
        client=Mock()
        client.wait_for_service.return_value=True
        response=object()
        client.call_async.side_effect=[self.future(error=RuntimeError("DDS error")),
                                      self.future(response=response)]
        self.assertIs(read_ros_service(client,object(),Mock(),name="/service",
                      stage="Read",timeouts=(1.,2.),log=lambda _:None),response)

    def test_live_model_splits_parameter_requests_and_keeps_lower_urdf_limit(self):
        def ns(**kwargs): return types.SimpleNamespace(**kwargs)
        class Request:
            def __init__(self):
                self.names=[]
                self.components=ns(components=0)
        class PType:
            PARAMETER_BOOL=1; PARAMETER_INTEGER=2; PARAMETER_DOUBLE=3; PARAMETER_STRING=4
        robot='<robot name="test">'
        parent=BASE
        for i,joint in enumerate(JOINTS):
            child=TIP if i==len(JOINTS)-1 else f"l{i}"
            robot+=f'<joint name="{joint}" type="revolute"><parent link="{parent}"/><child link="{child}"/><origin xyz="0 0 .1"/><axis xyz="0 0 1"/><limit lower="-2" upper="2" velocity="1.5"/></joint>'
            parent=child
        robot+="</robot>"
        requests=[]
        def read(client,request,spin,**kwargs):
            requests.append((kwargs["stage"],list(request.names)))
            if kwargs["stage"]=="Robot description":
                return ns(values=[ns(type=4,string_value=robot)])
            if "limits" in kwargs["stage"]:
                return ns(values=[v for _ in JOINTS for v in
                                  (ns(type=1,bool_value=True),ns(type=3,double_value=2.0))])
            return ns(scene=ns(robot_state=ns(joint_state=ns(name=JOINTS,position=[0.]*7))))
        rclpy=types.ModuleType("rclpy")
        rclpy.init=Mock();rclpy.ok=Mock(return_value=True);rclpy.shutdown=Mock()
        node=Mock();rclpy.create_node=Mock(return_value=node)
        executors=types.ModuleType("rclpy.executors")
        executor=Mock();executors.SingleThreadedExecutor=Mock(return_value=executor)
        ri=types.ModuleType("rcl_interfaces")
        ris=types.ModuleType("rcl_interfaces.srv");ris.GetParameters=ns(Request=Request)
        rim=types.ModuleType("rcl_interfaces.msg");rim.ParameterType=PType
        mi=types.ModuleType("moveit_msgs")
        mis=types.ModuleType("moveit_msgs.srv");mis.GetPlanningScene=ns(Request=Request)
        mim=types.ModuleType("moveit_msgs.msg");mim.PlanningSceneComponents=ns(ROBOT_STATE=2)
        modules={"rclpy":rclpy,"rclpy.executors":executors,"rcl_interfaces":ri,
                 "rcl_interfaces.srv":ris,"rcl_interfaces.msg":rim,"moveit_msgs":mi,
                 "moveit_msgs.srv":mis,"moveit_msgs.msg":mim}
        with patch.dict(sys.modules,modules),patch("Painting_Workspace.read_ros_service",side_effect=read):
            model,seed,vel,acc=live_model()
        self.assertEqual([len(names) for stage,names in requests],[1,14,14,0])
        self.assertEqual(seed,[0.]*7)
        self.assertEqual(vel,[1.5]*7)
        self.assertEqual(acc,[2.]*7)
        executor.shutdown.assert_called_once()
        node.destroy_node.assert_called_once()


class WorkspaceSettingsTests(unittest.TestCase):
    def load_module(self):
        # The CI environment has no Qt; the settings parser/writer itself is pure.
        qt=types.ModuleType("PySide6.QtCore"); qt.Qt=object()
        gui=types.ModuleType("PySide6.QtGui"); gui.QKeyEvent=object
        widgets=types.ModuleType("PySide6.QtWidgets")
        for name in ("QDialog","QDoubleSpinBox","QFormLayout","QGridLayout","QGroupBox",
                     "QHBoxLayout","QLabel","QLineEdit","QMessageBox","QPushButton",
                     "QScrollArea","QStyle","QVBoxLayout","QWidget"):
            setattr(widgets,name,type(name,(),{}))
        path=Path(__file__).resolve().parents[1]/"openarmx-painting-robot/ui/world_robot_settings.py"
        spec=importlib.util.spec_from_file_location("workspace_test_settings",path)
        module=importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,{"PySide6":types.ModuleType("PySide6"),
                        "PySide6.QtCore":qt,"PySide6.QtGui":gui,"PySide6.QtWidgets":widgets}):
            spec.loader.exec_module(module)
        return module

    def test_settings_legacy_defaults_and_roundtrip(self):
        m=self.load_module()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"settings.json"
            path.write_text('{"selected_robot":"robot1"}')
            cfg=m.load_world_robot_settings(path)
            self.assertEqual(m.workspace_motion_settings(cfg),dict(
                workspace_conveyor_speed_mm_s=30.,workspace_x_resolution_mm=5.,
                workspace_x_min_m=0.,workspace_x_max_m=5.1))
            cfg.update(workspace_conveyor_speed_mm_s=0.,workspace_x_resolution_mm=2.)
            m.save_world_robot_settings(path,cfg)
            self.assertEqual(m.load_world_robot_settings(path),cfg)

    def test_reject_inverted_bounds_and_nonfinite_speed(self):
        m=self.load_module()
        for settings in (dict(workspace_x_min_m=5.1,workspace_x_max_m=0),
                         dict(workspace_conveyor_speed_mm_s=float("nan")),
                         dict(workspace_conveyor_speed_mm_s=-1.)):
            with self.assertRaises(ValueError):
                m.workspace_motion_settings(settings)


if __name__=="__main__":
    unittest.main()

