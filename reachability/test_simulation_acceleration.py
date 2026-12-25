"""Offline guard tests for the Robot 1 fake-hardware acceleration override."""
import ast
import copy
import math
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
import unittest

ROOT=Path(__file__).resolve().parents[1]
PACKAGE=ROOT/"openarmx_ros2"/"openarmx_bimanual_moveit_config"


class SimulationAccelerationTests(unittest.TestCase):
    def simulation_nodes(self):
        path=PACKAGE/"launch"/"demo_sim.launch.py"
        node=next(n for n in ast.parse(path.read_text()).body
                  if isinstance(n,ast.FunctionDef) and n.name=="simulation_moveit_nodes")
        ns=dict(math=math,LaunchConfiguration=lambda x:x,Node=lambda **k:SimpleNamespace(**k),
                IfCondition=lambda x:x)
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec"),ns)
        return ns["simulation_moveit_nodes"]

    def params(self):
        return {"robot_description_planning":{"joint_limits":{
            f"openarmx_left_joint{i}":{"has_acceleration_limits":False,"max_acceleration":0.,
                                      "max_velocity":3.} for i in range(1,8)}}}

    def context(self, value="20", fake="true"):
        settings={"use_fake_hardware":fake,"joint_acceleration_limit":value,
                  "simulation_acceleration_limit":"","start_rviz":"false"}
        return SimpleNamespace(perform_substitution=lambda key:settings[key])

    def test_simulated_20_and_stricter_limit_no_shared_mutation(self):
        source=self.params()
        source["robot_description_planning"]["joint_limits"]["openarmx_left_joint2"].update(
            has_acceleration_limits=True,max_acceleration=7.)
        before=copy.deepcopy(source)
        nodes=self.simulation_nodes()(self.context(),source,"fake.rviz")
        limits=nodes[0].parameters[0]["robot_description_planning"]["joint_limits"]
        self.assertEqual(limits["openarmx_left_joint1"]["max_acceleration"],20.)
        self.assertEqual(limits["openarmx_left_joint2"]["max_acceleration"],7.)
        self.assertEqual(source,before)

    def test_no_real_hardware_or_invalid_override(self):
        for value,fake in [("20","false"),("21","true"),("0","true"),("nan","true"),("10.5","true")]:
            with self.subTest(value=value,fake=fake):
                with self.assertRaises(RuntimeError):
                    self.simulation_nodes()(self.context(value,fake),self.params(),"fake.rviz")

    def test_simulation_shell_per_robot_validation(self):
        source=(PACKAGE/"run_bimanual_moveit_sim.sh").read_text()
        start=source.index('JOINT_ACCELERATION_LIMIT="')
        end=source.index('echo "Starting MoveIt demo in SIMULATION mode..."',start)
        block=source[start:end]
        for r1,r2,ok in [("20","10",True),("21","10",False),("20","11",False),("0","1",False)]:
            with self.subTest(r1=r1,r2=r2):
                env={**os.environ,"OPENARMX_SIMULATION_ACCELERATION_LIMIT":r1,
                     "OPENARMX_JOINT_ACCELERATION_LIMIT":"1","OPENARMX_ROBOT2_JOINT_ACCELERATION_LIMIT":r2,
                     "OPENARMX_ROBOT3_JOINT_ACCELERATION_LIMIT":"1"}
                result=subprocess.run(["bash","-c",block+"\nprintf '%s' \"$JOINT_ACCELERATION_LIMIT\""],
                                      env=env,capture_output=True,text=True)
                self.assertEqual(result.returncode==0,ok)
                if ok:self.assertEqual(result.stdout,r1)
        self.assertIn("use_fake_hardware:=true",source)

    def test_control_station_override_is_simulation_only(self):
        path=ROOT/"controlstation"/"control_station"/"pages"/"painting_work.py"
        tree=ast.parse(path.read_text())
        assign=next(n for n in ast.walk(tree) if isinstance(n,ast.Assign)
                    and any(isinstance(t,ast.Name) and t.id=="simulation_override" for t in n.targets))
        for mode,expected in [("simulation","20"),("real",None)]:
            ns={"mode":mode,"os":SimpleNamespace(environ={"OPENARMX_SIMULATION_ACCELERATION_LIMIT":"20"})}
            exec(compile(ast.Module(body=[assign],type_ignores=[]),str(path),"exec"),ns)
            self.assertEqual(ns["simulation_override"],expected)


if __name__=="__main__":
    unittest.main()
