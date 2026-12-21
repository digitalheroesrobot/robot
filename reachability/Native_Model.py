#!/usr/bin/env python3
"""Read-only Robot 1 URDF request for conveyor-native numerical proposals."""
from pathlib import Path
import sys

def main(path):
    import rclpy
    from rcl_interfaces.srv import GetParameters
    from rcl_interfaces.msg import ParameterType
    rclpy.init()
    node=rclpy.create_node("conveyor_native_model")
    try:
        client=node.create_client(GetParameters,"/move_group/get_parameters")
        if not client.wait_for_service(timeout_sec=5.):
            raise RuntimeError("Robot 1 move_group parameter service unavailable")
        req=GetParameters.Request()
        req.names=["robot_description"]
        future=client.call_async(req)
        rclpy.spin_until_future_complete(node,future,timeout_sec=5.)
        if not future.done() or future.result() is None:
            raise RuntimeError("Robot 1 description request timed out")
        values=future.result().values
        if len(values)!=1 or values[0].type!=ParameterType.PARAMETER_STRING or not values[0].string_value:
            raise RuntimeError("Robot 1 robot_description missing")
        Path(path).write_text(values[0].string_value,encoding="utf-8")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__=="__main__":
    main(sys.argv[1])
