"""Headless Robot 2 integration and isolation regressions; no motion execution."""
import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace as N
import tempfile
import unittest
from unittest.mock import Mock,patch
import numpy as np

from Robot2_Analysis import BASE,TIP,JOINTS,NAMESPACE,PUBLISHERS,verify_model,graph
from Robot2_ATX_Scene import Robot2Scene
from Robot3_Analysis import JOINTS as R3_JOINTS, verify_model as verify_robot3
from AT3_Scene import FRAME,JOINTS as R1_JOINTS,check_offline_models
from ATX_Pose_Feasibility import scan
from Compute_Backend import ComputeBackend
from test_atx_pose import SimModel,Scene,pose
import test_atx_catalogue as catalogue_fixture
from test_trajectory_x_search import result
from core.trajectory_x_search import complete_result,search
from core.atx_group_availability import catalogue_filename


def model():
    return '<robot name="openarmx_robot2">'+''.join(f'<link name="{n}"/>' for n in (BASE,TIP))+''.join(f'<joint name="{n}"/>' for n in JOINTS)+'</robot>'


class Robot2Tests(unittest.TestCase):
    def test_model_scene_and_graph_isolated(self):
        xml=model()
        verify_model(xml)
        self.assertEqual(check_offline_models([xml]*3,frame=BASE,joints=JOINTS),frozenset([BASE]))
        with self.assertRaises(RuntimeError):verify_robot3(xml)
        with self.assertRaises(RuntimeError):verify_model(xml.replace('</robot>','<ros2_control/></robot>'))
        with self.assertRaises(RuntimeError):verify_model(xml.replace(BASE,FRAME))
        self.assertEqual(Robot2Scene.namespace,NAMESPACE)
        self.assertEqual(Robot2Scene.frame,BASE)
        self.assertTrue(set(JOINTS).isdisjoint(R1_JOINTS+R3_JOINTS))
        node=N(get_node_names_and_namespaces=lambda:[("move_group","/"),("move_group","/robot3"),("move_group","/robot2")],
               get_service_names_and_types=lambda:[("/robot2/check_state_validity",[])])
        self.assertEqual(graph(node)["move_group_count"],1)
        scene=N(robot_state=N(joint_state=N(name=JOINTS,position=list(range(7)))))
        np.testing.assert_equal(Robot2Scene.arm_state(scene),np.arange(7))
        scene.robot_state.joint_state.name=R3_JOINTS
        with self.assertRaises(ValueError):Robot2Scene.arm_state(scene)

    def test_atx_scan_uses_robot2_transform_and_joint_names(self):
        robot=np.eye(4);robot[0,3]=.21
        r=scan(SimModel(),[pose(0)],np.eye(4),robot,.3,.4,.1,Scene(),workers=1,
               backend=ComputeBackend("cpu",log=lambda _:None),envelope=False,
               progress=lambda _:None,joint_names=JOINTS)
        self.assertEqual(r["joint_names"],JOINTS)
        self.assertFalse(r["executable"])
        for st in r["stations"]:
            self.assertAlmostEqual(st["solutions"][0]["joints_rad"][0],st["x_m"]-.21)

    def test_catalogue_roundtrip_and_reject_other_robots(self):
        f=catalogue_fixture.CatalogueTests();f.setUp()
        with self.assertRaises(ValueError):f.load(robot_name="robot2")
        f.result.update(robot_name="robot2",joint_names=JOINTS)
        self.assertTrue(catalogue_filename(f.load(robot_name="robot2")).startswith("robot2_"))
        for name in ("robot1","robot3"):
            with self.assertRaises(ValueError):f.load(robot_name=name)
        f.result["joint_names"]=R3_JOINTS
        with self.assertRaises(ValueError):f.load(robot_name="robot2")

    def test_stationary_plan_identity_and_dispatch(self):
        r=result(3,.59,True)
        r["painting_plan"].update(robot="robot2",frame=BASE,joint_names=JOINTS)
        self.assertTrue(complete_result(r,3,.59,robot_name="robot2"))
        for name in ("robot1","robot3"):
            self.assertFalse(complete_result(r,3,.59,robot_name=name))
        r["painting_plan"]["frame"]=FRAME
        self.assertFalse(complete_result(r,3,.59,robot_name="robot2"))
        args=dict(robot_product_transform=np.eye(4),product_world_x_m=.59,
            world_x_robot_direction=[1.,0.,0.],search_context={},robot_name="robot2",
            fixed_x_filter=True)
        with patch.dict(os.environ,{"OPENARMX_ANALYSIS_ROBOT":""}),patch("core.robot3_stationary.run_stationary",return_value="robot2") as worker:
            self.assertEqual(search([],np.eye(4),"mm",Path("."),**args),"robot2")
            self.assertEqual(worker.call_args.kwargs["robot_name"],"robot2")
        with patch.dict(os.environ,{"OPENARMX_ANALYSIS_ROBOT":"robot3"}):
            with self.assertRaisesRegex(RuntimeError,"active isolated robot"):
                search([],np.eye(4),"mm",Path("."),**args)

    def test_stationary_worker_requires_matching_isolation(self):
        from Robot2_Stationary import main
        with patch.dict(os.environ,{"OPENARMX_ANALYSIS_ROBOT":"robot3","ROS_LOCALHOST_ONLY":"1"}):
            with self.assertRaisesRegex(RuntimeError,"robot2 stationary"):
                main()

    def test_compensated_merge_identity(self):
        from test_at4_merge import MergeTests
        from core.at4_merge import merge_at4_pairs
        f=MergeTests();f.setUp()
        try:
            a=f.pair("a",[("1",[0,1],[.4,.43])]);b=f.pair("b",[("1",[0,1],[.5,.53])])
            for p in (a,b):
                side=Path(str(p)+".joints.json")
                groups=json.loads(side.read_text())
                groups[0].update(robot_name="robot2",joint_names=JOINTS)
                side.write_text(json.dumps(groups))
            groups=json.loads(merge_at4_pairs([b,a],30,robot_name="robot2")["joints"])
            self.assertEqual([g["robot_name"] for g in groups],["robot2"]*2)
            self.assertEqual(groups[1]["joint_names"],JOINTS)
            self.assertAlmostEqual(groups[1]["time_s"][0],.1/.03)
            for robot in ("robot1","robot3"):
                with self.assertRaisesRegex(ValueError,"robot identity"):
                    merge_at4_pairs([a,b],30,robot_name=robot)
        finally:f.doCleanups()

    def test_robot2_launch_is_hardware_free_and_uses_robot2_model(self):
        path=Path(__file__).resolve().parents[1]/"openarmx_ros2/openarmx_bimanual_moveit_config/launch/robot2_reachability.launch.py"
        if not path.exists():path=Path(__file__).with_name("robot2_reachability.launch.py")
        tree=ast.parse(path.read_text())
        defs=[n for n in tree.body if isinstance(n,ast.FunctionDef)]
        import math
        import xml.etree.ElementTree as ET
        with tempfile.TemporaryDirectory() as d:
            config=Path(d)/"config";config.mkdir()
            (config/"openarmx_robot2.srdf").write_text('<robot name="openarmx_robot2"/>')
            params={"robot_description_planning":{"joint_limits":{
                j:dict(has_acceleration_limits=True,max_acceleration=3.) for j in R1_JOINTS}},
                "moveit_simple_controller_manager":{"controller_names":["legacy_controller"]},
                "robot_description_kinematics":{"left_arm":{}}}
            loader=Mock()
            loader.return_value.to_moveit_configs.return_value.to_dict.return_value=params
            xacro=Mock();xacro.process_file.return_value.toxml.return_value=model().replace('</robot>','<ros2_control/></robot>')
            ns=dict(os=os,Path=Path,ET=ET,math=math,xacro=xacro,get_package_share_directory=lambda _:d,
                    MoveItConfigsBuilder=loader,Node=lambda **kw:N(**kw),
                    LaunchDescription=lambda nodes:nodes,RegisterEventHandler=lambda a:a,
                    OnProcessExit=lambda **kw:kw,EmitEvent=lambda **kw:kw,Shutdown=lambda **kw:kw)
            exec(compile(ast.Module(body=defs,type_ignores=[]),str(path),"exec"),ns)
            with patch.dict(os.environ,{"ROS_LOCALHOST_ONLY":"0","OPENARMX_ANALYSIS_ROBOT":"robot2"}):
                with self.assertRaisesRegex(RuntimeError,"isolated"):
                    ns["generate_launch_description"]()
            with patch.dict(os.environ,{"ROS_LOCALHOST_ONLY":"1","OPENARMX_ANALYSIS_ROBOT":"robot2"}):
                actions=ns["generate_launch_description"]()
            nodes=actions[-3:]
            self.assertEqual([n.package for n in nodes],["joint_state_publisher","robot_state_publisher","moveit_ros_move_group"])
            self.assertTrue(all(n.namespace==NAMESPACE for n in nodes))
            self.assertEqual([n.name for n in nodes[:2]],list(PUBLISHERS))
            cfg=nodes[-1].parameters[0]
            verify_model(cfg["robot_description"])
            self.assertTrue(str(xacro.process_file.call_args.args[0]).endswith("robot2_v10_1.urdf.xacro"))
            self.assertEqual(cfg["robot_description_kinematics"],{"robot2_left_arm":{}})
            self.assertFalse(cfg["allow_trajectory_execution"])
            self.assertFalse(cfg["moveit_manage_controllers"])
            self.assertNotIn("moveit_simple_controller_manager",cfg)
            self.assertEqual(set(cfg["robot_description_planning"]["joint_limits"]),set(JOINTS))
            self.assertTrue(all(j["max_acceleration"]==3. for j in cfg["robot_description_planning"]["joint_limits"].values()))

    def test_ui_analysis_buttons_for_robot2(self):
        from test_waypoint_ui_workflow import handler
        refresh=handler("app/main_window.py","_refresh_analysis_buttons",STAGE_SPRAY_SIMULATION=6)
        window=N(viewer=N(_interactive_spray_records=[{},{}]),active_stage=6,
                 _operation_running=False,_runtime_retry_busy=False,selected_robot="robot2",
                 **{name:Mock() for name in ("analyse_trajectory_button","analyse_trajectory_2_button",
                        "analyse_trajectory_3_button","analyse_trajectory_4_button","runtime_retry_button")})
        refresh(window)
        window.analyse_trajectory_button.setEnabled.assert_called_once_with(False)
        for i in (2,3,4):getattr(window,f"analyse_trajectory_{i}_button").setEnabled.assert_called_once_with(True)

    def test_robot2_side_dynamics_profile(self):
        from test_side_surface_recovery import SideRecoveryTests
        from Fixed_X_Dynamics import _robot3_side
        f=SideRecoveryTests();f.setUp()
        f.m.names=JOINTS
        ids=[t.row_index for t in f.targets]
        self.assertTrue(_robot3_side(f.m,f.node,ids))
        f.node.fixed_x_hole_rows={ids[0]}
        self.assertFalse(_robot3_side(f.m,f.node,ids))


if __name__=="__main__":unittest.main()
