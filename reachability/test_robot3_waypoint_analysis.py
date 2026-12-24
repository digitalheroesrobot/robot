"""Headless isolation tests for the Robot 3 waypoint/ATX phase."""
import unittest
import numpy as np
from types import SimpleNamespace
from Robot3_Analysis import BASE,TIP,JOINTS,NAMESPACE,verify_model,graph
from Robot3_ATX_Scene import Robot3Scene
from AT3_Scene import FRAME,JOINTS as R1_JOINTS,Session,check_offline_models
from ATX_Pose_Feasibility import scan
from Compute_Backend import ComputeBackend
from test_atx_pose import SimModel,Scene,pose
from test_atx_catalogue import CatalogueTests
from core.atx_group_availability import catalogue_filename

def model():
    return '<robot name="openarmx_robot3">'+''.join(f'<link name="{n}"/>' for n in (BASE,TIP)) + ''.join(f'<joint name="{n}"/>' for n in JOINTS)+'</robot>'

class Robot3Tests(unittest.TestCase):
    def test_models_are_distinct_and_no_hardware(self):
        xml=model()
        verify_model(xml)
        self.assertEqual(check_offline_models([xml]*3,frame=BASE,joints=JOINTS),frozenset([BASE]))
        with self.assertRaises(RuntimeError): check_offline_models([xml]*3)
        with self.assertRaises(RuntimeError): verify_model(xml.replace('</robot>','<ros2_control/></robot>'))
        with self.assertRaises(RuntimeError): verify_model(xml.replace(BASE,FRAME))
        self.assertEqual(Session.namespace,"")
        self.assertEqual(Robot3Scene.namespace,NAMESPACE)
        self.assertEqual(Robot3Scene.frame,BASE)
        self.assertTrue(set(JOINTS).isdisjoint(R1_JOINTS))
    def test_graph_ignores_global_robot1_for_count(self):
        node=SimpleNamespace(get_node_names_and_namespaces=lambda:[("move_group","/"),("move_group","/robot3")],
                             get_service_names_and_types=lambda:[("/robot3/check_state_validity",[])])
        self.assertEqual(graph(node)["move_group_count"],1)
        self.assertEqual(graph(node)["services"],["/robot3/check_state_validity"])
    def test_arm_state_checks_robot3_joints(self):
        scene=SimpleNamespace(robot_state=SimpleNamespace(joint_state=SimpleNamespace(name=JOINTS,position=list(range(7)))))
        np.testing.assert_array_equal(Robot3Scene.arm_state(scene),np.arange(7))
        with self.assertRaises(ValueError): Session.arm_state(scene)
    def test_scan_world_x_uses_selected_robot_transform(self):
        robot=np.eye(4); robot[0,3]=.2
        result=scan(SimModel(),[pose(0)],np.eye(4),robot,.2,.4,.1,Scene(),
                    workers=1,backend=ComputeBackend("cpu",log=lambda _:None),envelope=False,
                    progress=lambda _:None,joint_names=JOINTS)
        self.assertEqual(result["joint_names"],JOINTS)
        self.assertFalse(result["executable"])
        for station in result["stations"]:
            self.assertAlmostEqual(station["solutions"][0]["joints_rad"][0],station["x_m"]-.2)
    def test_catalogue_rejects_cross_robot_load(self):
        fixture=CatalogueTests();fixture.setUp()
        with self.assertRaises(ValueError):fixture.load(robot_name="robot3")
        fixture.result["robot_name"]="robot3";fixture.result["joint_names"]=JOINTS
        with self.assertRaises(ValueError):fixture.load()
        result=fixture.load(robot_name="robot3")
        self.assertTrue(catalogue_filename(result).startswith("robot3_"))
        self.assertFalse(result["executable"])



class StationaryPythonTests(unittest.TestCase):
    def test_compatible_environment_is_probed_before_use(self):
        from pathlib import Path
        from unittest.mock import patch
        from core.robot3_stationary import stationary_environment
        import os
        runtime=SimpleNamespace(sourced_command=lambda command:command)
        calls=[];logs=[]
        def runner(command,**kwargs):
            calls.append(kwargs["env"])
            return SimpleNamespace(returncode=0,stdout="OPENARMX_ABI_OK 1.26.4 /system/numpy 1.11.4 /system/scipy")
        with patch.dict(os.environ,{"PYTHONPATH":"/incompatible/editor","VIRTUAL_ENV":"/editor"}):
            python,env=stationary_environment(runtime,Path("/example/reachability"),logs.append,runner=runner)
            self.assertEqual(os.environ["PYTHONPATH"],"/incompatible/editor")
        self.assertEqual(python,"/usr/bin/python3")
        self.assertEqual(env["PYTHONNOUSERSITE"],"1")
        self.assertNotIn("PYTHONPATH",env)
        self.assertEqual(len(calls),1)

    def test_incompatible_environment_fails_before_launch_with_traceback(self):
        from pathlib import Path
        from core.robot3_stationary import stationary_environment
        runtime=SimpleNamespace(sourced_command=lambda command:command)
        def runner(*args,**kwargs):
            return SimpleNamespace(returncode=1,stdout="ValueError: numpy.dtype size changed")
        with self.assertRaisesRegex(RuntimeError,"No compatible Robot 2/3 ROS Python environment") as error:
            stationary_environment(runtime,Path("/example/reachability"),lambda _:None,runner=runner)
        self.assertIn("numpy.dtype size changed",str(error.exception))

if __name__=="__main__": unittest.main()
