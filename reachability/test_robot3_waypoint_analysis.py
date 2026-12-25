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
            return SimpleNamespace(returncode=0,stdout="OPENARMX_ABI_OK 1.26.4 /system/numpy 1.11.4 /system/scipy\nOPENARMX_COMPUTE cpu CPU CPU explicitly selected")
        with patch.dict(os.environ,{"PYTHONPATH":"/incompatible/editor","VIRTUAL_ENV":"/editor","OPENARMX_COMPUTE_BACKEND":"cpu"}):
            python,env=stationary_environment(runtime,Path("/example/reachability"),logs.append,runner=runner)
            self.assertEqual(os.environ["PYTHONPATH"],"/incompatible/editor")
        self.assertEqual(python,"/usr/bin/python3")
        self.assertEqual(env["PYTHONNOUSERSITE"],"1")
        self.assertNotIn("PYTHONPATH",env)
        self.assertEqual(len(calls),1)

    def test_gpu_preferred_only_after_abi_passes(self):
        from pathlib import Path
        from unittest.mock import patch
        from core.robot3_stationary import stationary_environment
        import os
        calls=[];logs=[]
        def runner(command,**kwargs):
            env=kwargs["env"];calls.append(env)
            self.assertIn("from scipy.optimize import least_squares",command[-1])
            self.assertIn("ComputeBackend(configured_mode()",command[-1])
            abi="OPENARMX_ABI_OK 1.26.4 /numpy 1.11.4 /scipy\n"
            gpu="OPENARMX_COMPUTE auto GPU CUDA self-test passed"
            cpu="OPENARMX_COMPUTE auto CPU ModuleNotFoundError: No module named 'cupy'"
            return SimpleNamespace(returncode=0,stdout=abi+(cpu if env.get("PYTHONNOUSERSITE") else gpu))
        with patch.dict(os.environ,{"PYTHONPATH":"/editor","PYTHONNOUSERSITE":"1","OPENARMX_COMPUTE_BACKEND":"auto"}):
            _,env=stationary_environment(SimpleNamespace(sourced_command=lambda c:c),Path("/example/reachability"),logs.append,runner=runner)
            self.assertEqual(os.environ["PYTHONNOUSERSITE"],"1")
        self.assertEqual(len(calls),1)
        self.assertEqual(len(logs),1)
        self.assertNotIn("GPU unavailable",logs[0])
        self.assertNotIn("PYTHONNOUSERSITE",env)
        self.assertNotIn("PYTHONPATH",env)
        self.assertIn("GPU CUDA self-test passed",logs[-1])

    def test_all_robots_and_analysis_stages_use_successful_gpu_environment(self):
        from pathlib import Path
        from unittest.mock import patch
        from core.robot3_stationary import stationary_environment
        import os
        runtime=SimpleNamespace(sourced_command=lambda c:c)
        for robot in ("robot1","robot2","robot3"):
            for stage in ("ATX","AT2","AT3","AT4"):
                logs=[];calls=[]
                def runner(command,**kwargs):
                    e=kwargs["env"];calls.append(e)
                    self.assertEqual(e["ROS_DOMAIN_ID"],"25")
                    self.assertEqual(e["ROS_LOCALHOST_ONLY"],"0")
                    self.assertNotIn("PYTHONHOME",e)
                    self.assertNotIn("PYTHONPATH",e)
                    self.assertNotIn("PYTHONNOUSERSITE",e)
                    return SimpleNamespace(returncode=0,stdout="OPENARMX_ABI_OK numpy /user/numpy scipy /user/scipy\nOPENARMX_COMPUTE auto GPU CUDA self-test passed")
                with patch.dict(os.environ,{"PYTHONNOUSERSITE":"1","PYTHONHOME":"/gui","PYTHONPATH":"/editor","ROS_DOMAIN_ID":"25","ROS_LOCALHOST_ONLY":"0"},clear=True):
                    python,env=stationary_environment(runtime,Path("/example/reachability"),logs.append,runner=runner,stage=stage,robot_name=robot)
                    self.assertEqual(os.environ["PYTHONNOUSERSITE"],"1")
                self.assertEqual(python,"/usr/bin/python3")
                self.assertEqual(len(calls),1)
                self.assertEqual(len(logs),1)
                self.assertIn(f"[{stage} PYTHON] {robot.upper()} SELECTED",logs[0])
                self.assertIn("GPU CUDA self-test passed",logs[0])

    def test_rejected_candidate_not_reported_as_failure_when_gpu_works(self):
        from pathlib import Path
        from unittest.mock import patch
        from core.robot3_stationary import stationary_environment
        import os
        logs=[]
        def runner(command,**kwargs):
            if not kwargs["env"].get("PYTHONNOUSERSITE"):
                return SimpleNamespace(returncode=1,stdout="ValueError: numpy.dtype size changed")
            return SimpleNamespace(returncode=0,stdout="OPENARMX_ABI_OK numpy /system/numpy scipy /system/scipy\nOPENARMX_COMPUTE auto GPU CUDA self-test passed")
        with patch.dict(os.environ,{},clear=True):
            _,env=stationary_environment(SimpleNamespace(sourced_command=lambda c:c),Path("/example/reachability"),logs.append,runner=runner)
        self.assertEqual(env["PYTHONNOUSERSITE"],"1")
        self.assertEqual(len(logs),1)
        self.assertNotIn("probe failed",logs[0])

    def test_cpu_fallback_preserves_clean_environment_if_user_abi_fails(self):
        from pathlib import Path
        from unittest.mock import patch
        from core.robot3_stationary import stationary_environment
        import os
        def runner(command,**kwargs):
            if kwargs["env"].get("PYTHONNOUSERSITE")=="1":
                return SimpleNamespace(returncode=0,stdout="OPENARMX_ABI_OK 1.24 /numpy 1.10 /scipy\nOPENARMX_COMPUTE auto CPU Missing CuPy")
            return SimpleNamespace(returncode=1,stdout="ValueError: numpy.dtype size changed")
        logs=[]
        with patch.dict(os.environ,{},clear=True):
            _,env=stationary_environment(SimpleNamespace(sourced_command=lambda c:c),Path("/example/reachability"),logs.append,runner=runner)
        self.assertEqual(env["PYTHONNOUSERSITE"],"1")
        self.assertEqual(env["OPENARMX_COMPUTE_BACKEND"],"cpu")
        self.assertIn("CPU fallback",logs[-1])

    def test_cuda_crash_or_timeout_after_abi_uses_cpu_only(self):
        from pathlib import Path
        from unittest.mock import patch
        from core.robot3_stationary import stationary_environment
        import os,subprocess
        for timeout in (False,True):
            def runner(command,**kwargs):
                if not kwargs["env"].get("PYTHONNOUSERSITE"):
                    return SimpleNamespace(returncode=1,stdout="ValueError: numpy.dtype size changed")
                abi="OPENARMX_ABI_OK 1.24 /numpy 1.10 /scipy\n"
                if timeout: raise subprocess.TimeoutExpired(command,25,output=abi.encode())
                return SimpleNamespace(returncode=-11,stdout=abi)
            with patch.dict(os.environ,{},clear=True):
                _,env=stationary_environment(SimpleNamespace(sourced_command=lambda c:c),Path("/example/reachability"),lambda _:None,runner=runner)
            self.assertEqual(env["OPENARMX_COMPUTE_BACKEND"],"cpu")
            self.assertEqual(env["PYTHONNOUSERSITE"],"1")

    def test_incompatible_environment_fails_before_launch_with_traceback(self):
        from pathlib import Path
        from core.robot3_stationary import stationary_environment
        runtime=SimpleNamespace(sourced_command=lambda command:command)
        def runner(*args,**kwargs):
            return SimpleNamespace(returncode=1,stdout="ValueError: numpy.dtype size changed")
        with self.assertRaisesRegex(RuntimeError,"No compatible Robot 1/2/3 ROS Python environment") as error:
            stationary_environment(runtime,Path("/example/reachability"),lambda _:None,runner=runner)
        self.assertIn("numpy.dtype size changed",str(error.exception))

if __name__=="__main__": unittest.main()
