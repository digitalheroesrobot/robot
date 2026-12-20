"""Fixed-X numerical screening of ideal surface strokes, not collision certification."""
import json
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation
from Painting_Workspace import BASE, TIP, JOINTS, fast_axial_solve, read_ros_service
from Axial_IK import AxialIK


def screen(model, strokes, world_product, world_robots, *, budget_s=90., stop=lambda:None):
    output={}
    for name,world_robot in world_robots.items():
        deadline=time.monotonic()+budget_s/max(1,len(world_robots))
        transform=np.linalg.inv(world_robot)@world_product
        rot=transform[:3,:3]
        groups=[]
        for stroke in strokes:
            seed=model.center.copy(); statuses=[]
            for point in stroke["points"]:
                stop()
                if time.monotonic()>deadline:
                    statuses.append("UNTESTED"); continue
                pos=rot@(np.asarray(point["nozzle"])/1000)+transform[:3,3]
                orientation=rot@Rotation.from_quat(point["quat"]).as_matrix()
                result=fast_axial_solve(model,pos,orientation,seed,stop)
                if result is None:
                    for initial in (seed,model.center):
                        if time.monotonic()>deadline: break
                        result=model.solve(pos,orientation,initial)
                        if result is not None: break
                if result is None:
                    statuses.append("UNRESOLVED")
                else:
                    seed=result[0]
                    statuses.append("IK_CANDIDATE")
            groups.append(statuses)
        output[name]=groups
    return output


def main():
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rcl_interfaces.srv import GetParameters
    from rcl_interfaces.msg import ParameterType
    request=json.load(open(sys.argv[1]))
    rclpy.init(); node=rclpy.create_node("standard_waypoint_screen")
    executor=SingleThreadedExecutor(); executor.add_node(node)
    try:
        client=node.create_client(GetParameters,"/move_group/get_parameters")
        req=GetParameters.Request(); req.names=["robot_description"]
        response=read_ros_service(client,req,executor.spin_until_future_complete,
            name="/move_group/get_parameters",stage="Standard workspace robot model")
        value=response.values[0]
        if value.type!=ParameterType.PARAMETER_STRING or not value.string_value:
            raise RuntimeError("No live robot model")
        model=AxialIK(value.string_value,BASE,TIP,JOINTS)
        result=screen(model,request["strokes"],np.asarray(request["world_product"]),
            {k:np.asarray(v) for k,v in request["world_robots"].items()})
        with open(sys.argv[2],"w") as stream: json.dump(result,stream)
    finally:
        executor.shutdown(); node.destroy_node(); rclpy.shutdown()


if __name__=="__main__":
    main()
