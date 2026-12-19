#!/usr/bin/env python3
"""Robot 1 fixed-X simulation controller. Default is NO motion (preflight).

The original CSV controller is unchanged. Never silently use a different IK
branch, skip a group, or fall back to the original controller on rejection.
"""
import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
from scipy.spatial.transform import Rotation
import signal
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"reachability"))
from Axial_IK import AxialIK
from Painting_Plan import model_signature
from Painting_Timing import PlanRejected, clean_positions, retime, validation_samples, validate_paint_geometry

JOINTS=[f"openarmx_left_joint{i}" for i in range(1,8)]
FRAME="openarmx_body_link0"
TIP="openarmx_left_hand_tcp"
GROUP="left_arm"
MESH_ID="pump_collision"
START_TOL=0.001  # rad; conservative simulation start-state gate


def load_job(csv_path):
    csv_path=Path(csv_path)
    data=json.loads(Path(str(csv_path)+".plan.json").read_text(encoding="utf-8"))
    if (data.get("schema")!=1 or data.get("status")!="JOINT_GEOMETRY_ONLY"
            or data.get("frame")!=FRAME or data.get("joint_names")!=JOINTS
            or data.get("robot")!="robot1"
            or data.get("csv_sha256")!=hashlib.sha256(csv_path.read_bytes()).hexdigest()):
        raise PlanRejected("Stale or incompatible plan; reanalyse and export the exact CSV")
    with csv_path.open(newline="",encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    groups={}
    previous=None
    for r in rows:
        gid=r["group_id"]
        if gid!=previous and gid in groups:
            raise PlanRejected("Non-contiguous CSV group")
        groups.setdefault(gid,[]).append([float(r[k]) for k in ("x","y","z","qx","qy","qz","qw")])
        previous=gid
    sections=data["sections"]
    if not sections or list(groups)!=[str(g["group_id"]) for g in sections]:
        raise PlanRejected("CSV group order/count mismatch")
    for section in sections:
        p=np.asarray(groups[str(section["group_id"])])
        q=np.asarray(section["poses"])
        if (p.shape!=q.shape or len(p)<2 or not np.isfinite(p).all()
                or not np.isfinite(q).all() or np.max(np.linalg.norm(p[:,:3]-q[:,:3],axis=1))>1e-6
                or np.min(np.abs(np.sum(p[:,3:]*q[:,3:],axis=1)))<1-1e-7):
            raise PlanRejected("CSV pose mismatch")
        segments=section["segments"]
        if not segments or [s["kind"] for s in segments]!=["transfer"]*(len(segments)-1)+["paint"]:
            raise PlanRejected("Missing painting or invalid transfer sequence")
        for segment in segments:
            clean_positions(segment["positions"])
    speed=float(data["painting_speed_mm_s"])
    if not math.isfinite(speed) or speed<=0 or not math.isfinite(float(data["world_x_m"])):
        raise PlanRejected("Invalid painting speed or product position")
    return data


def expected_stl(path, job):
    """Use exactly the same mesh loader, units and CAD origin as RViz."""
    import trimesh
    path=Path(path)
    if not path.is_file() or path.suffix.lower()!=".stl":
        raise PlanRejected("Load a valid product STL in Control Station")
    mesh=trimesh.load(str(path),force="mesh",process=True)
    if not isinstance(mesh,trimesh.Trimesh):
        raise PlanRejected("Invalid product STL")
    vertices=np.asarray(mesh.vertices,dtype=float)*.001
    faces=np.asarray(mesh.faces)
    if (not len(vertices) or not len(faces) or not np.isfinite(vertices).all()
            or not mesh.is_watertight or np.any(mesh.area_faces<=0)):
        raise PlanRejected("Selected product STL must be a closed, nondegenerate collision mesh")
    matrix=np.asarray(job["robot_product_transform"],dtype=float)
    if (matrix.shape!=(4,4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3],[0,0,0,1],atol=1e-8)
            or not np.allclose(matrix[:3,:3].T@matrix[:3,:3],np.eye(3),atol=1e-7)
            or not np.isclose(np.linalg.det(matrix[:3,:3]),1.,atol=1e-7)):
        raise PlanRejected("Invalid analysed product pose")
    return vertices@matrix[:3,:3].T+matrix[:3,3],faces


def meshes_match(actual, actual_faces, expected, expected_faces):
    if (actual.shape!=expected.shape or actual_faces.shape!=expected_faces.shape
            or not np.issubdtype(actual_faces.dtype,np.integer)
            or not np.isfinite(actual).all() or np.any(actual_faces<0)
            or np.any(actual_faces>=len(actual))):
        return False
    if np.array_equal(actual_faces,expected_faces) and np.allclose(actual,expected,atol=1e-7,rtol=0):
        return True
    # Compare full triangles, not just bounds or a file name. Canonicalize their
    # vertex order and triangle order to tolerate MoveIt index rearrangements.
    def canonical(v,f):
        t=v[f]
        t=np.take_along_axis(t,np.lexsort((t[:,:,2],t[:,:,1],t[:,:,0]),axis=1)[:,:,None],axis=1)
        t=t.reshape(-1,9)
        return t[np.lexsort(t.T[::-1])]
    return np.allclose(canonical(actual,actual_faces),canonical(expected,expected_faces),atol=1e-7,rtol=0)


def verify_fake_hardware_components(components):
    """Read the actual ROS control service on Humble and later releases.

    Humble exposes the loaded plugin as class_type. Newer releases expose
    plugin_name. Missing or unknown identity must never authorize motion.
    """
    allowed={"fake_components/GenericSystem","mock_components/GenericSystem"}
    if not components:
        raise PlanRejected("Simulation-only: no live hardware components")
    names=set()
    for component in components:
        plugin=getattr(component,"plugin_name",None)
        if not hasattr(component,"plugin_name"):
            plugin=getattr(component,"class_type",None)
        old_type=getattr(component,"class_type",None)
        if (plugin not in allowed
                or (old_type and old_type!=plugin)
                or getattr(getattr(component,"state",None),"label",None)!="active"):
            raise PlanRejected(
                f"Simulation-only: {getattr(component,'name','unknown')} "
                f"has unverified or inactive hardware plugin {plugin!r}")
        names.update(i.name.split("/")[0] for i in component.command_interfaces)
    if not set(JOINTS)<=names:
        raise PlanRejected("Fake hardware does not expose all Robot 1 joints")


LIMIT_KEYS=("has_velocity_limits","max_velocity","has_acceleration_limits","max_acceleration",
            "has_position_limits","min_position","max_position","has_jerk_limits","max_jerk")


def resolve_joint_limits(model, values, PT, velocity_scale, acceleration_scale):
    """Use live URDF bounds plus explicit MoveIt position overrides.

    Humble leaves optional min/max_position parameters unset when the URDF
    already defines position limits. Dynamics must still be positive and
    explicitly enabled; no replacement velocity/acceleration is invented.
    """
    if len(values)!=len(JOINTS)*len(LIMIT_KEYS):
        raise PlanRejected("Incomplete live joint limits")
    lower=np.asarray(model.lower,dtype=float).copy()
    upper=np.asarray(model.upper,dtype=float).copy()
    if (lower.shape!=(len(JOINTS),) or upper.shape!=lower.shape
            or not np.isfinite(lower).all() or not np.isfinite(upper).all()
            or np.any(lower>=upper)):
        raise PlanRejected("Invalid live URDF joint position bounds")
    if not 0<velocity_scale<=1 or not 0<acceleration_scale<=1:
        raise PlanRejected("Motion scales must be in (0, 1]")
    velocity,acceleration,jerk=[],[],[]
    inherited=[]
    for i,j in enumerate(JOINTS):
        k=dict(zip(LIMIT_KEYS,values[i*len(LIMIT_KEYS):(i+1)*len(LIMIT_KEYS)]))
        def flag(key, optional=False):
            v=k[key]
            if optional and v.type==PT.PARAMETER_NOT_SET:
                return False
            if v.type!=PT.PARAMETER_BOOL:
                raise PlanRejected(f"{j}.{key}: missing or invalid Boolean limit flag")
            return bool(v.bool_value)
        def number(key, optional=False, positive=False):
            v=k[key]
            if optional and v.type==PT.PARAMETER_NOT_SET:
                return None
            if v.type==PT.PARAMETER_DOUBLE:
                n=float(v.double_value)
            elif v.type==PT.PARAMETER_INTEGER:
                n=float(v.integer_value)
            else:
                raise PlanRejected(f"{j}.{key}: missing or invalid numeric joint limit")
            if not math.isfinite(n) or (positive and n<=0.):
                raise PlanRejected(f"{j}.{key}: invalid numeric joint limit {n}")
            return n
        if not flag("has_velocity_limits") or not flag("has_acceleration_limits"):
            raise PlanRejected(f"{j}: enabled velocity/acceleration limits required")
        velocity.append(number("max_velocity",positive=True)*velocity_scale)
        acceleration.append(number("max_acceleration",positive=True)*acceleration_scale)

        # MoveIt's robot model loader applies each explicit position override
        # independently. Keep the URDF side wherever no override exists,
        # and never widen a URDF bound, even if a YAML override is wider.
        flag("has_position_limits",optional=True)
        lo=number("min_position",optional=True)
        hi=number("max_position",optional=True)
        if lo is None or hi is None:
            inherited.append(j)
        if lo is not None:
            lower[i]=max(lower[i],lo)
        if hi is not None:
            upper[i]=min(upper[i],hi)
        if lower[i]>=upper[i]:
            raise PlanRejected(f"{j}: incompatible URDF and MoveIt position bounds")
        jerk.append(number("max_jerk",positive=True) if flag("has_jerk_limits",optional=True) else np.inf)

    model.lower=lower
    model.upper=upper
    return np.asarray(velocity),np.asarray(acceleration),np.asarray(jerk),inherited


def same(a,b):
    return np.max(np.abs(np.asarray(a)-np.asarray(b)))<=START_TOL


def make_queue(job, initial, approach, prepare):
    """No motion here. Only the first spray-off approach may be replanned."""
    queue=[]
    current=np.asarray(initial)
    for i,section in enumerate(job["sections"]):
        segments=section["segments"]
        if i==0:
            # The saved offline start state need not equal actual simulation
            # state. Approach the exact selected *joint* configuration.
            target=clean_positions(segments[-1]["positions"])[0]
            if np.max(np.abs(current-target))>1e-8:
                candidate=approach(current,target)
                if candidate is None:
                    raise PlanRejected("Initial joint-space approach failed")
                item=prepare(candidate,None)
                if item is None:
                    raise PlanRejected("Empty initial approach")
                if not same(current,item["positions"][0]) or not same(item["positions"][-1],target):
                    raise PlanRejected("Initial approach endpoint mismatch")
                queue.append(("approach",section["group_id"],item))
                current=item["positions"][-1]
            segments=segments[-1:]
        for segment in segments:
            points=clean_positions(segment["positions"])
            if np.max(np.abs(current-points[0]))>1e-8:
                raise PlanRejected(f"Group {section['group_id']}: disconnected selected joint path")
            # Preserve the analysed joint branch, including all spray-off paths.
            paint=segment["kind"]=="paint"
            item=prepare(points,section["poses"] if paint else None)
            if item is None:
                if paint:
                    raise PlanRejected("Empty painting trajectory")
                continue
            queue.append((segment["kind"],section["group_id"],item))
            current=item["positions"][-1]
    if sum(k=="paint" for k,_,_ in queue)!=len(job["sections"]):
        raise PlanRejected("Incomplete painting plan")
    return queue


class Runtime:
    def __init__(self, args):
        import rclpy
        from rclpy.action import ActionClient
        from rclpy.serialization import serialize_message
        from controller_manager_msgs.srv import ListHardwareComponents, ListControllers
        from rcl_interfaces.srv import GetParameters
        from moveit_msgs.srv import GetPlanningScene, GetStateValidity, GetMotionPlan
        from moveit_msgs.action import ExecuteTrajectory
        from moveit_msgs.msg import RobotTrajectory
        from std_msgs.msg import String
        self.ros=rclpy
        self.node=rclpy.create_node("openarmx_validated_painting")
        self.args=args
        self.serialize=serialize_message
        self.cancel=False
        self.active=None
        self.clients={}
        for typ,name in [(ListHardwareComponents,"/controller_manager/list_hardware_components"),
                         (GetParameters,"/move_group/get_parameters"),
                         (GetParameters,"/left_joint_trajectory_controller/get_parameters"),
                         (ListControllers,"/controller_manager/list_controllers"),
                         (GetPlanningScene,"/get_planning_scene"),
                         (GetStateValidity,"/check_state_validity"),
                         (GetMotionPlan,"/plan_kinematic_path")]:
            self.clients[name]=self.node.create_client(typ,name)
        self.executor=ActionClient(self.node,ExecuteTrajectory,"/execute_trajectory")
        self.status=self.node.create_publisher(String,"/monitor_status",10)
        self.monitor=self.node.create_publisher(RobotTrajectory,"/monitored_trajectory",10)
        from tf2_ros import Buffer, TransformListener
        self.tf=Buffer()
        self.tf_listener=TransformListener(self.tf,self.node)

    def emit(self,event,message,extra=None):
        from std_msgs.msg import String
        print(f"[MONITOR] {event}: {message}",flush=True)
        m=String()
        m.data=json.dumps(dict(event=event,message=message,extra=json.dumps(extra or {}),
                               stamp=self.node.get_clock().now().nanoseconds*1e-9))
        self.status.publish(m)

    def check_cancel(self):
        if self.cancel or not self.ros.ok():
            raise PlanRejected("Cancelled")

    def call(self,name,request,timeout=15.):
        self.check_cancel()
        client=self.clients[name]
        if not client.wait_for_service(timeout_sec=timeout):
            raise PlanRejected(f"Service unavailable: {name}")
        future=client.call_async(request)
        deadline=time.monotonic()+timeout
        while not future.done():
            self.check_cancel()
            if time.monotonic()>deadline:
                raise PlanRejected(f"Service timeout: {name}")
            self.ros.spin_once(self.node,timeout_sec=.05)
        value=future.result()
        if value is None:
            raise PlanRejected(f"No response: {name}")
        return value

    def verify_simulation(self):
        from controller_manager_msgs.srv import ListHardwareComponents
        components=self.call("/controller_manager/list_hardware_components",ListHardwareComponents.Request()).component
        verify_fake_hardware_components(components)
        from controller_manager_msgs.srv import ListControllers
        from rcl_interfaces.srv import GetParameters
        controllers=self.call("/controller_manager/list_controllers",ListControllers.Request()).controller
        if not any(c.name=="left_joint_trajectory_controller" and c.state=="active"
                   and c.type=="joint_trajectory_controller/JointTrajectoryController" for c in controllers):
            raise PlanRejected("Expected active Robot 1 joint trajectory controller")
        req=GetParameters.Request()
        req.names=["interpolation_method"]
        vals=self.call("/left_joint_trajectory_controller/get_parameters",req).values
        if len(vals)!=1 or vals[0].string_value not in ("splines","spline"):
            raise PlanRejected("Controller must use validated spline interpolation")
        if self.node.get_node_names_and_namespaces().count(("move_group","/"))!=1:
            raise PlanRejected("Expected exactly one global MoveIt instance")

    def parameters(self,names):
        from rcl_interfaces.srv import GetParameters
        req=GetParameters.Request()
        req.names=list(names)
        result=self.call("/move_group/get_parameters",req).values
        if len(result)!=len(names):
            raise PlanRejected("Incomplete live MoveIt parameters")
        return result

    def load_model(self,job):
        from rcl_interfaces.msg import ParameterType as PT
        urdf=self.parameters(["robot_description"])[0].string_value
        model=AxialIK(urdf,FRAME,TIP,JOINTS)
        if model_signature(model)!=job["model_signature"]:
            raise PlanRejected("Robot TCP chain changed since analysis")
        self.parameter_names=[f"robot_description_planning.joint_limits.{j}.{k}"
                              for j in JOINTS for k in LIMIT_KEYS]
        values=self.parameters(self.parameter_names)
        self.velocity,self.acceleration,self.jerk,inherited=resolve_joint_limits(
            model,values,PT,self.args.velocity_scale,self.args.acceleration_scale)
        self.model=model
        self.limit_parameters=values
        print(f"[JOINT LIMITS VERIFIED] URDF position bounds retained where MoveIt overrides "
              f"are unset ({len(inherited)}/{len(JOINTS)} joints). "
              f"Live velocity, acceleration and enabled jerk limits verified.",flush=True)
        self.robot_description=urdf

    def scene(self):
        from moveit_msgs.msg import PlanningSceneComponents as C
        from moveit_msgs.srv import GetPlanningScene
        req=GetPlanningScene.Request()
        req.components.components=(C.ROBOT_STATE|C.ROBOT_STATE_ATTACHED_OBJECTS|
            C.WORLD_OBJECT_GEOMETRY|C.ALLOWED_COLLISION_MATRIX|C.TRANSFORMS|C.OCTOMAP|
            C.LINK_PADDING_AND_SCALING)
        return self.call("/get_planning_scene",req).scene

    def scene_signature(self, scene):
        # Exclude changing joint-state timestamps/left joints; include world,
        # attached bodies, other joints and allowed collision matrix.
        other=sorted((n,p) for n,p in zip(scene.robot_state.joint_state.name,scene.robot_state.joint_state.position)
                     if n not in JOINTS)
        parts=[scene.world,scene.allowed_collision_matrix,scene.robot_state.multi_dof_joint_state]
        parts+=list(scene.fixed_frame_transforms)+list(scene.link_padding)+list(scene.link_scale)
        parts+=list(scene.robot_state.attached_collision_objects)
        # Strip header timestamps, but never discard frame IDs or geometry.
        def clear_stamps(msg):
            if hasattr(msg,"header"):
                msg.header.stamp.sec=msg.header.stamp.nanosec=0
            if hasattr(msg,"get_fields_and_field_types"):
                for name in msg.get_fields_and_field_types():
                    value=getattr(msg,name)
                    if hasattr(value,"get_fields_and_field_types"):
                        clear_stamps(value)
                    elif isinstance(value,(list,tuple)):
                        for elem in value:
                            if hasattr(elem,"get_fields_and_field_types"):
                                clear_stamps(elem)
        serial=[]
        for msg in parts:
            msg=copy.deepcopy(msg)
            clear_stamps(msg)
            serial.append(self.serialize(msg))
        return hashlib.sha256(b"".join(serial)+json.dumps(other).encode()).hexdigest()

    def joint_state(self,scene):
        s=scene.robot_state.joint_state
        if len(s.name)!=len(s.position) or len(set(s.name))!=len(s.name):
            raise PlanRejected("Invalid live robot state")
        try:
            p=np.array([s.position[s.name.index(n)] for n in JOINTS])
        except ValueError as exc:
            raise PlanRejected("Live joint state incomplete") from exc
        if not np.isfinite(p).all():
            raise PlanRejected("Nonfinite live state")
        return p

    def verify_product_mesh(self,job):
        vertices,faces=expected_stl(self.args.product_stl, job)
        scene=self.scene()
        if any(o.id=="openarmx_fixed_x_painting_product" for o in scene.world.collision_objects):
            raise PlanRejected("Old embedded product collision object still present; restart the simulation")
        registered=[o for o in scene.world.collision_objects if o.id==MESH_ID]
        if (len(registered)!=1 or len(registered[0].meshes)!=1
                or len(registered[0].mesh_poses)!=1 or registered[0].primitives
                or registered[0].planes):
            raise PlanRejected("Product collision object missing in live planning scene")
        live=registered[0].meshes[0]
        if (len(live.vertices)!=len(vertices) or len(live.triangles)!=len(faces)):
            raise PlanRejected("Live product mesh differs from selected STL")
        # MoveIt can return geometry in its planning frame rather than FRAME.
        # Compare the complete actual mesh in Robot 1 base coordinates.
        o=registered[0]
        def pose_matrix(p):
            t=np.eye(4)
            t[:3,:3]=Rotation.from_quat([p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w]).as_matrix()
            t[:3,3]=[p.position.x,p.position.y,p.position.z]
            return t
        tf=np.eye(4)
        if o.header.frame_id!=FRAME:
            from rclpy.time import Time
            deadline=time.monotonic()+5.
            while not self.tf.can_transform(FRAME,o.header.frame_id,Time()):
                self.check_cancel()
                if time.monotonic()>deadline:
                    raise PlanRejected("Product collision frame transform unavailable")
                self.ros.spin_once(self.node,timeout_sec=.05)
            value=self.tf.lookup_transform(FRAME,o.header.frame_id,Time()).transform
            tf[:3,:3]=Rotation.from_quat([value.rotation.x,value.rotation.y,value.rotation.z,value.rotation.w]).as_matrix()
            tf[:3,3]=[value.translation.x,value.translation.y,value.translation.z]
        if hasattr(o,"pose"):
            tf=tf@pose_matrix(o.pose)
        tf=tf@pose_matrix(o.mesh_poses[0])
        actual=np.array([[p.x,p.y,p.z] for p in live.vertices])@tf[:3,:3].T+tf[:3,3]
        actual_faces=np.array([list(f.vertex_indices) for f in live.triangles])
        if not meshes_match(actual,actual_faces,vertices,faces):
            raise PlanRejected("Live product mesh pose or triangles differ from selected STL / analysed pose")
        # Never use a collision allow-list exemption for the product.
        acm=scene.allowed_collision_matrix
        if MESH_ID in acm.entry_names:
            i=acm.entry_names.index(MESH_ID)
            if any(acm.entry_values[i].enabled):
                raise PlanRejected("Product collision exemptions present")
        if any(acm.default_entry_values):
            raise PlanRejected("Default collision exemptions prevent strict product validation")
        print(f"[COLLISION VERIFIED] {self.args.product_stl}: {len(faces)} triangles at analysed Robot 1 pose.",flush=True)
        return scene

    def state_with(self,q):
        state=copy.deepcopy(self.base_state)
        state.is_diff=False
        for n,p in zip(JOINTS,q):
            state.joint_state.position[state.joint_state.name.index(n)]=float(p)
        return state

    def approach(self,start,target):
        from moveit_msgs.msg import Constraints,JointConstraint
        from moveit_msgs.srv import GetMotionPlan
        req=GetMotionPlan.Request()
        m=req.motion_plan_request
        m.group_name=GROUP
        m.start_state=self.state_with(start)
        m.num_planning_attempts=3
        m.allowed_planning_time=10.
        m.max_velocity_scaling_factor=self.args.velocity_scale
        m.max_acceleration_scaling_factor=self.args.acceleration_scale
        m.goal_constraints=[Constraints(joint_constraints=[
            JointConstraint(joint_name=n,position=float(p),tolerance_above=.0001,
                           tolerance_below=.0001,weight=1.) for n,p in zip(JOINTS,target)])]
        res=self.call("/plan_kinematic_path",req,20.).motion_plan_response
        if res.error_code.val!=1:
            return None
        jt=res.trajectory.joint_trajectory
        idx=[list(jt.joint_names).index(n) for n in JOINTS]
        q=[start]+[[point.positions[i] for i in idx] for point in jt.points]
        if not same(q[-1],target):
            return None
        # Close tiny joint-target tolerance explicitly, then validate that bridge.
        return [*q,target]

    def prepare(self,points,poses):
        from moveit_msgs.srv import GetStateValidity
        plan=retime(points,self.model,self.velocity,self.acceleration,
                    paint_speed=self.speed if poses is not None else None,jerk=self.jerk)
        if plan is None:
            return None
        samples=list(validation_samples(plan))
        if poses is not None:
            validate_paint_geometry(plan,self.model,poses,samples)
        for _,q in samples:
            self.check_cancel()
            key=np.asarray(q,dtype=np.float64).tobytes()
            if key not in self.checked:
                req=GetStateValidity.Request()
                req.group_name=GROUP
                req.robot_state=self.state_with(q)
                if not self.call("/check_state_validity",req).valid:
                    raise PlanRejected("Collision or invalid state in retimed trajectory")
                self.checked.add(key)
        print(f"[PREFLIGHT] {'PAINT' if poses is not None else 'TRANSFER'}: "
              f"{plan['duration']:.3f}s, {len(samples)} collision samples",flush=True)
        return plan

    def recheck(self, expected):
        self.verify_simulation()
        scene=self.scene()
        if self.scene_signature(scene)!=self.initial_scene_signature:
            raise PlanRejected("Planning scene changed since preflight")
        if not same(self.joint_state(scene),expected):
            raise PlanRejected("Measured joint state differs from preflight start")
        if self.parameters(self.parameter_names)!=self.limit_parameters or self.parameters(["robot_description"])[0].string_value!=self.robot_description:
            raise PlanRejected("Live robot limits/model changed since preflight")

    def execute(self,plan):
        from moveit_msgs.msg import RobotTrajectory
        from moveit_msgs.action import ExecuteTrajectory
        from trajectory_msgs.msg import JointTrajectoryPoint
        from action_msgs.msg import GoalStatus
        trajectory=RobotTrajectory()
        trajectory.joint_trajectory.joint_names=JOINTS
        for t,p,v,a in zip(plan["times"],plan["positions"],plan["velocities"],plan["accelerations"]):
            point=JointTrajectoryPoint(positions=p.tolist(),velocities=v.tolist(),accelerations=a.tolist())
            point.time_from_start.sec,point.time_from_start.nanosec=divmod(round(t*1e9),10**9)
            trajectory.joint_trajectory.points.append(point)
        if not self.executor.wait_for_server(timeout_sec=5.):
            raise PlanRejected("MoveIt execution action unavailable")
        self.monitor.publish(trajectory)
        goal=ExecuteTrajectory.Goal(trajectory=trajectory)
        future=self.executor.send_goal_async(goal)
        # Do not abandon a pending action request on cancellation: obtain its
        # handle first, then cancel the accepted goal.
        deadline=time.monotonic()+10.
        while not future.done():
            if time.monotonic()>deadline:
                raise PlanRejected("Execution goal acknowledgement timed out")
            self.ros.spin_once(self.node,timeout_sec=.05)
        self.active=future.result()
        if self.active is None or not self.active.accepted:
            raise PlanRejected("Execution goal rejected")
        result=self.active.get_result_async()
        deadline=time.monotonic()+plan["duration"]+15.
        next_scene_check=time.monotonic()+.5
        while not result.done():
            self.check_cancel()
            if time.monotonic()>deadline:
                raise PlanRejected("Execution timed out")
            self.ros.spin_once(self.node,timeout_sec=.05)
            if time.monotonic()>=next_scene_check:
                if self.scene_signature(self.scene())!=self.initial_scene_signature:
                    raise PlanRejected("Scene changed during simulated execution")
                next_scene_check=time.monotonic()+.5
        response=result.result()
        self.active=None
        if response.status!=GoalStatus.STATUS_SUCCEEDED or response.result.error_code.val!=1:
            raise PlanRejected("MoveIt execution failed")
        self.recheck(plan["positions"][-1])

    def run(self,job):
        self.verify_simulation()
        print("[SIMULATION VERIFIED] Active fake hardware and spline controller.",flush=True)
        self.load_model(job)
        scene=self.verify_product_mesh(job)
        self.base_state=scene.robot_state
        self.initial_scene_signature=self.scene_signature(scene)
        self.speed=float(job["painting_speed_mm_s"])/1000.
        self.checked=set()
        start=self.joint_state(scene)
        queue=make_queue(job,start,self.approach,self.prepare)
        self.recheck(start)
        self.emit("JOB_PREFLIGHT_COMPLETED",f"{len(job['sections'])} groups; {len(queue)} segments; no motion issued")
        if not self.args.execute_simulation:
            return
        self.emit("RECORD_START","Starting validated simulation recording")
        first=True
        for kind,gid,plan in queue:
            self.recheck(plan["positions"][0])
            if kind=="paint":
                if first:
                    self.emit("PAINTING_START","Starting validated simulation painting")
                    first=False
                self.emit("GROUP_START",f"Group {gid}",{"group_id":gid})
            self.execute(plan)
            if kind=="paint":
                self.emit("GROUP_END",f"Group {gid} completed",{"group_id":gid})
        self.emit("RECORD_STOP","Simulation recording completed")
        self.emit("PROGRAM_END","CSV TCP PATH COMPLETED")

    def close(self):
        if self.active is not None:
            future=self.active.cancel_goal_async()
            self.ros.spin_until_future_complete(self.node,future,timeout_sec=5.)
        self.node.destroy_node()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv",required=True)
    parser.add_argument("--product-stl",required=True,help="Same millimetre STL loaded in Control Station")
    parser.add_argument("--velocity-scale",type=float,required=True)
    parser.add_argument("--acceleration-scale",type=float,required=True)
    parser.add_argument("--execute-simulation",action="store_true",help="Execute only after full live preflight and fake hardware verification")
    parser.add_argument("--stationary-world-x",type=float,required=True,
                        help="Operator-confirmed stationary product World X (m)")
    args=parser.parse_args()
    if not 0<args.velocity_scale<=1 or not 0<args.acceleration_scale<=1:
        parser.error("Motion scales must be in (0, 1]")
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    runtime=None
    try:
        job=load_job(args.csv)
        if not math.isfinite(args.stationary_world_x) or abs(args.stationary_world_x-float(job["world_x_m"]))>1e-6:
            raise PlanRejected("Stationary product X must match exported plan")
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        runtime=Runtime(args)
        def stop(*_):
            runtime.cancel=True
        signal.signal(signal.SIGINT,stop)
        signal.signal(signal.SIGTERM,stop)
        runtime.run(job)
        return 0
    except (ValueError,RuntimeError,OSError,KeyError,TypeError,IndexError) as exc:
        if runtime is not None:
            runtime.emit("ROBOT_STOP",str(exc))
        else:
            print(f"[PREFLIGHT FAILED] {exc}",file=sys.stderr)
        return 2
    finally:
        if runtime is not None:
            runtime.close()
        if rclpy.ok():
            rclpy.shutdown()


if __name__=="__main__":
    sys.exit(main())
