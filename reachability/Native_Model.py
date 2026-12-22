#!/usr/bin/env python3
"""Read-only Robot 1 URDF request for conveyor-native numerical proposals."""
from pathlib import Path
import sys
import json
import math
import xml.etree.ElementTree as ET

def main(path, limits_path=None):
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
        urdf=values[0].string_value
        if limits_path:
            joints=[f"openarmx_left_joint{i}" for i in range(1,8)]
            prefix="robot_description_planning.joint_limits."
            names=[prefix+j+"."+key for j in joints for kind in ("velocity","acceleration")
                   for key in (f"has_{kind}_limits",f"max_{kind}")]
            req=GetParameters.Request(); req.names=names
            future=client.call_async(req)
            rclpy.spin_until_future_complete(node,future,timeout_sec=5.)
            if not future.done() or future.result() is None or len(future.result().values)!=len(names):
                raise RuntimeError("Robot 1 live velocity/acceleration limits unavailable")
            response=future.result().values
            urdf_joints={j.get("name"):j.find("limit") for j in ET.fromstring(urdf).findall("joint")}
            velocity=[]; acceleration=[]
            for i,j in enumerate(joints):
                for k,destination in enumerate((velocity,acceleration)):
                    flag,value=response[4*i+2*k:4*i+2*k+2]
                    if flag.type!=ParameterType.PARAMETER_BOOL or not flag.bool_value:
                        raise RuntimeError(f"Missing enabled motion limit for {j}")
                    number=(float(value.double_value) if value.type==ParameterType.PARAMETER_DOUBLE else
                            float(value.integer_value) if value.type==ParameterType.PARAMETER_INTEGER else float("nan"))
                    if k==0:
                        urdf_velocity=float(urdf_joints[j].get("velocity"))
                        if not math.isfinite(urdf_velocity) or urdf_velocity<=0:
                            raise RuntimeError(f"Invalid URDF velocity limit for {j}")
                        number=min(number,urdf_velocity)
                    if not math.isfinite(number) or number<=0:
                        raise RuntimeError(f"Invalid motion limit for {j}")
                    destination.append(number)
            Path(limits_path).write_text(json.dumps(dict(velocity=velocity,acceleration=acceleration),
                allow_nan=False),encoding="utf-8")
        Path(path).write_text(urdf,encoding="utf-8")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__=="__main__":
    main(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else None)
