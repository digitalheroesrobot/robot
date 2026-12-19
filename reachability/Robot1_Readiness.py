#!/usr/bin/env python3
"""Read-only Robot 1 graph and service readiness; no commands or scene writes."""
import argparse
import json
import math
import time

JOINTS = [f"openarmx_left_joint{i}" for i in range(1, 8)]
PARAM_PREFIX = "robot_description_planning.joint_limits."
COMMON_SERVICES = {"/move_group/get_parameters", "/get_planning_scene"}
TRAJECTORY_SERVICES = COMMON_SERVICES | {
    "/compute_ik", "/check_state_validity", "/compute_cartesian_path", "/plan_kinematic_path",
}
RESULT_PREFIX = "ROBOT1_READINESS_JSON="


def graph_snapshot(node):
    return {
        "move_group_count": sum(name == "move_group" and ns == "/"
                                for name, ns in node.get_node_names_and_namespaces()),
        "services": sorted(name for name, _ in node.get_service_names_and_types()),
    }


def evaluate(graph, parameters=None, state=None):
    """Keep legacy trajectory readiness separate from stricter workspace dynamics."""
    result = dict(trajectory_ready=False, workspace_ready=False,
                  trajectory_reason="", workspace_reason="")
    def blocked(reason):
        return {**result, "trajectory_reason":reason, "workspace_reason":reason}
    n = graph["move_group_count"]
    if n != 1:
        return blocked("No global /move_group found." if n == 0 else
                       f"{n} global /move_group nodes found; resolve duplicate nodes.")
    services = set(graph["services"])
    missing = COMMON_SERVICES - services
    if missing:
        return blocked("Waiting for " + ", ".join(sorted(missing)))
    if parameters is None or state is None:
        return blocked("Waiting for live robot description, joint limits and robot state.")
    if not parameters.get("robot_description"):
        return blocked("Live robot_description unavailable.")
    if not all(j in state and math.isfinite(state[j]) for j in JOINTS):
        return blocked("Incomplete or invalid Robot 1 current joint state.")
    def positive(value):
        return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and value>0.
    if not all(parameters.get(PARAM_PREFIX+j+".has_velocity_limits") is True
               and positive(parameters.get(PARAM_PREFIX+j+".max_velocity")) for j in JOINTS):
        return blocked("Missing or invalid live Robot 1 velocity limits.")
    trajectory_missing = TRAJECTORY_SERVICES - services
    result["trajectory_ready"] = not trajectory_missing
    result["trajectory_reason"] = ("Ready: read-only checks passed; planning services discovered."
        if not trajectory_missing else "Waiting for "+", ".join(sorted(trajectory_missing)))
    if not all(parameters.get(PARAM_PREFIX+j+".has_acceleration_limits") is True
               and positive(parameters.get(PARAM_PREFIX+j+".max_acceleration")) for j in JOINTS):
        result["workspace_reason"]="Workspace requires enabled, positive live acceleration limits."
    else:
        result["workspace_ready"]=True
        result["workspace_reason"]="Ready: live model, motion limits and robot state received."
    return result


def discover(node, executor, seconds=2., recovery_seconds=5.):
    """Give slow DDS discovery extra time without delaying the normal path.

    A late participant or missing service is not proof that a launch failed.
    Reuse the same ROS node during the grace period instead of restarting DDS.
    """
    def spin_for(duration):
        deadline=time.monotonic()+duration
        while time.monotonic()<deadline:
            executor.spin_once(timeout_sec=min(.2,max(0.,deadline-time.monotonic())))
    spin_for(seconds)
    graph=graph_snapshot(node)
    if graph["move_group_count"]==1 and COMMON_SERVICES.issubset(graph["services"]):
        return graph
    deadline=time.monotonic()+recovery_seconds
    # Keep the extra discovery bounded. A duplicate remains a hard failure
    # unless the live graph genuinely resolves to exactly one node.
    while time.monotonic()<deadline:
        executor.spin_once(timeout_sec=min(.2,max(0.,deadline-time.monotonic())))
        graph=graph_snapshot(node)
        if graph["move_group_count"]==1 and COMMON_SERVICES.issubset(graph["services"]):
            return graph
    return graph_snapshot(node)


def probe(node, executor, graph):
    # Only reads parameters and robot state. No plan, move, execution,
    # controller switch, parameter write or collision scene update.
    from Painting_Workspace import read_ros_service
    from rcl_interfaces.srv import GetParameters
    from rcl_interfaces.msg import ParameterType
    from moveit_msgs.srv import GetPlanningScene
    from moveit_msgs.msg import PlanningSceneComponents
    if graph["move_group_count"]!=1 or not COMMON_SERVICES.issubset(graph["services"]):
        return evaluate(graph)
    param_client=node.create_client(GetParameters,"/move_group/get_parameters")
    scene_client=node.create_client(GetPlanningScene,"/get_planning_scene")
    parameters={}
    def read(client,request,name,stage):
        return read_ros_service(client,request,executor.spin_until_future_complete,
            name=name,stage=stage,timeouts=(3.,),discovery_timeout=2.,log=lambda _:None)
    def get(names,stage):
        request=GetParameters.Request()
        request.names=names
        values=read(param_client,request,"/move_group/get_parameters",stage).values
        if len(values)!=len(names):
            raise RuntimeError(f"{stage}: incomplete parameter response")
        for name,p in zip(names,values):
            value=None
            if p.type==ParameterType.PARAMETER_BOOL: value=p.bool_value
            elif p.type==ParameterType.PARAMETER_INTEGER: value=p.integer_value
            elif p.type==ParameterType.PARAMETER_DOUBLE: value=p.double_value
            elif p.type==ParameterType.PARAMETER_STRING: value=p.string_value
            parameters[name]=value
    try:
        get(["robot_description"],"Robot description")
        get([PARAM_PREFIX+j+"."+k for j in JOINTS for k in
             ("has_velocity_limits","max_velocity")],"Joint velocity limits")
        request=GetPlanningScene.Request()
        request.components.components=PlanningSceneComponents.ROBOT_STATE
        joint_state=read(scene_client,request,"/get_planning_scene","Current robot state").scene.robot_state.joint_state
        if len(joint_state.name)!=len(joint_state.position) or len(set(joint_state.name))!=len(joint_state.name):
            raise RuntimeError("Invalid current robot state")
        state=dict(zip(joint_state.name,joint_state.position))
    except Exception as exc:
        return dict(trajectory_ready=False,workspace_ready=False,
                    trajectory_reason=str(exc),workspace_reason=str(exc))
    # The original Cartesian feature does not require an explicit positive
    # acceleration parameter to start. Do not block it merely because the
    # stricter independent workspace screen lacks dynamic limits.
    try:
        get([PARAM_PREFIX+j+"."+k for j in JOINTS for k in
             ("has_acceleration_limits","max_acceleration")],"Joint acceleration limits")
    except Exception as exc:
        result=evaluate(graph,parameters,state)
        result["workspace_ready"]=False
        result["workspace_reason"]=str(exc)
        return result
    return evaluate(graph,parameters,state)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--discover",action="store_true")
    args=parser.parse_args()
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    rclpy.init()
    node=None
    executor=None
    try:
        node=rclpy.create_node("robot1_readiness_probe")
        executor=SingleThreadedExecutor()
        executor.add_node(node)
        graph=discover(node,executor)
        result=graph if args.discover else probe(node,executor,graph)
        if not args.discover:
            final_graph=graph_snapshot(node)
            if final_graph["move_group_count"] != 1:
                result=evaluate(final_graph)
        print(RESULT_PREFIX+json.dumps(result,allow_nan=False),flush=True)
    finally:
        if executor is not None:
            if node is not None:
                executor.remove_node(node)
            executor.shutdown()
        if node is not None: node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


if __name__=="__main__":
    main()
