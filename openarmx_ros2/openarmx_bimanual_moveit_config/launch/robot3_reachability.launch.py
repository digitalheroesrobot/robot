"""Hardware-free Robot 3 analysis using the existing V10_1 CAD and SRDF."""
from pathlib import Path
import xml.etree.ElementTree as ET
import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    # Keep the simulation model geometry exactly; remove only control hardware.
    description = Path(get_package_share_directory('openarmx_description'))
    config = Path(get_package_share_directory('openarmx_bimanual_moveit_config')) / 'config'
    model = ET.fromstring(xacro.process_file(str(description/'urdf/robot/robot3_v10_1.urdf.xacro')).toxml())
    for element in list(model):
        if element.tag == 'ros2_control': model.remove(element)
    if any(e.tag.rsplit('}',1)[-1] in ('hardware','ros2_control') for e in model.iter()):
        raise RuntimeError('Robot 3 analysis model contains hardware')
    urdf = ET.tostring(model, encoding='unicode')
    srdf = (config/'openarmx_robot3.srdf').read_text()
    # Reuse the shipped planning/kinematics and limits configuration, without
    # starting any controllers or trajectory execution manager.
    def rename(value):
        if isinstance(value,dict): return {rename(k):rename(v) for k,v in value.items()}
        if isinstance(value,list): return [rename(v) for v in value]
        if isinstance(value,str):
            return (value.replace("openarmx_left_","openarmx_robot3_left_")
                    .replace("openarmx_body_link0","openarmx_robot3_body_link0")
                    .replace("left_arm","robot3_left_arm"))
        return value
    params=rename(MoveItConfigsBuilder("openarmx_bimanual",
        package_name="openarmx_bimanual_moveit_config").to_moveit_configs().to_dict())
    for key in ("sensors","moveit_simple_controller_manager","moveit_controller_manager"):
        params.pop(key,None)
    params.update(robot_description=urdf,robot_description_semantic=srdf,
                  allow_trajectory_execution=False,use_sim_time=False)
    params.setdefault("planning_scene_monitor_options",{})["joint_state_topic"]="/robot3/joint_states"
    # Only pose/scene services are needed. Never load controller plugins.
    namespace = '/robot3'
    common = dict(namespace=namespace,output='screen',parameters=[{'robot_description':urdf}])
    jsp = Node(package='joint_state_publisher',executable='joint_state_publisher',
               name='robot3_reachability_joint_state_publisher',**common)
    rsp = Node(package='robot_state_publisher',executable='robot_state_publisher',
               name='robot3_reachability_robot_state_publisher',**common)
    move = Node(package='moveit_ros_move_group',executable='move_group',namespace=namespace,output='screen',
                parameters=[params],
                remappings=[('joint_states','/robot3/joint_states')])
    nodes=(jsp,rsp,move)
    return LaunchDescription([*[RegisterEventHandler(OnProcessExit(target_action=n,
        on_exit=[EmitEvent(event=Shutdown(reason='Robot 3 analysis process exited'))])) for n in nodes],*nodes])
