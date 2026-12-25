"""Hardware-free Robot 2 analysis using the existing V10_1 CAD and SRDF."""
from pathlib import Path
import xml.etree.ElementTree as ET
import math
import os
import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def analysis_only_parameters(params):
    """Configure the Humble execution-manager dependency without any controllers."""
    # MoveItCpp 2.5.x constructs TrajectoryExecutionManager unconditionally.
    # Leaving moveit_controller_manager unset can leave its internal node null
    # and crash in initialize(), even with allow_trajectory_execution=False.
    # The simple plugin supports an absent controller_names parameter: its
    # initialize() returns with zero controller handles. Do not pass an empty
    # YAML sequence (Humble can infer the wrong ROS parameter array type).
    for key in tuple(params):
        if (key == "sensors" or key == "moveit_controller_manager"
                or key == "moveit_simple_controller_manager"
                or key.startswith("moveit_simple_controller_manager.")):
            params.pop(key)
    params.update(
        moveit_controller_manager="moveit_simple_controller_manager/MoveItSimpleControllerManager",
        moveit_manage_controllers=False,
        allow_trajectory_execution=False,
    )
    disabled = set(params.get("disable_capabilities", "").split())
    disabled.update(("move_group/MoveGroupExecuteTrajectoryAction",
                     "move_group/MoveGroupMoveAction"))
    params["disable_capabilities"] = " ".join(sorted(disabled))
    return params


def generate_launch_description():
    if os.environ.get("ROS_LOCALHOST_ONLY")!="1" or os.environ.get("OPENARMX_ANALYSIS_ROBOT")!="robot2":
        raise RuntimeError("Launch Robot 2 reachability through its isolated analysis runtime")
    # Keep the simulation model geometry exactly; remove only control hardware.
    description = Path(get_package_share_directory('openarmx_description'))
    config = Path(get_package_share_directory('openarmx_bimanual_moveit_config')) / 'config'
    model = ET.fromstring(xacro.process_file(str(description/'urdf/robot/robot2_v10_1.urdf.xacro')).toxml())
    for element in list(model):
        if element.tag == 'ros2_control': model.remove(element)
    if any(e.tag.rsplit('}',1)[-1] in ('hardware','ros2_control') for e in model.iter()):
        raise RuntimeError('Robot 2 analysis model contains hardware')
    urdf = ET.tostring(model, encoding='unicode')
    srdf = (config/'openarmx_robot2.srdf').read_text()
    # Reuse the shipped planning/kinematics and limits configuration, without
    # starting any controllers or allowing trajectory execution.
    def rename(value):
        if isinstance(value,dict): return {rename(k):rename(v) for k,v in value.items()}
        if isinstance(value,list): return [rename(v) for v in value]
        if isinstance(value,str):
            return (value.replace("openarmx_left_","openarmx_robot2_left_")
                    .replace("openarmx_body_link0","openarmx_robot2_body_link0")
                    .replace("left_arm","robot2_left_arm"))
        return value
    params=rename(MoveItConfigsBuilder("openarmx_bimanual",
        package_name="openarmx_bimanual_moveit_config").to_moveit_configs().to_dict())
    params=analysis_only_parameters(params)
    # Robot 2 is an offline model. Use the same conservative 10 rad/s²
    # analysis ceiling as Robot 1, retaining stricter configured limits.
    limits=params["robot_description_planning"]["joint_limits"]
    for i in range(1,8):
        joint=limits[f"openarmx_robot2_left_joint{i}"]
        enabled=joint.get("has_acceleration_limits")
        acceleration=joint.get("max_acceleration")
        if (type(enabled) is not bool or isinstance(acceleration,bool) or not isinstance(acceleration,(int,float))
                or not math.isfinite(acceleration) or acceleration<0 or (enabled and acceleration<=0)):
            raise ValueError("Invalid Robot 2 analysis acceleration limit")
        joint["has_acceleration_limits"]=True
        joint["max_acceleration"]=min(float(acceleration),10.) if acceleration>0 else 10.
    params.update(robot_description=urdf,robot_description_semantic=srdf,use_sim_time=False)
    params.setdefault("planning_scene_monitor_options",{})["joint_state_topic"]="/robot2/joint_states"
    # Only pose/scene services are needed. The empty simple manager is an
    # internal MoveIt dependency, not a ROS controller or motion endpoint.
    namespace = '/robot2'
    common = dict(namespace=namespace,output='screen',parameters=[{'robot_description':urdf}])
    jsp = Node(package='joint_state_publisher',executable='joint_state_publisher',
               name='robot2_reachability_joint_state_publisher',**common)
    rsp = Node(package='robot_state_publisher',executable='robot_state_publisher',
               name='robot2_reachability_robot_state_publisher',**common)
    move = Node(package='moveit_ros_move_group',executable='move_group',namespace=namespace,output='screen',
                parameters=[params],
                remappings=[('joint_states','/robot2/joint_states')])
    nodes=(jsp,rsp,move)
    return LaunchDescription([*[RegisterEventHandler(OnProcessExit(target_action=n,
        on_exit=[EmitEvent(event=Shutdown(reason='Robot 2 analysis process exited'))])) for n in nodes],*nodes])
