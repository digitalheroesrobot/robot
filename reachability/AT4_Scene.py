"""Exact AT4 moving-scene checks with pose-only mesh updates and batched reads.

No collision result is cached. AT3 keeps its original Session implementation.
"""
import copy
import json
import time
import numpy as np
from scipy.spatial.transform import Rotation

from AT3_Scene import (Session, FRAME, MESH_ID, OFFLINE_PUBLISHERS,
                       product_object, pose_matrix, rigid, _scene_fields)


class BudgetExceeded(RuntimeError):
    """Not a candidate rejection: stop the whole search and restore the scene."""


class AnalysisBudget:
    def __init__(self, seconds=270., clock=time.monotonic):
        self.clock=clock
        self.started=clock()
        self.end=self.started+seconds
        self.cleanup=False

    def reserve_moving_side_search(self,count):
        """Reserve a bounded numerical search before any collision samples."""
        if self.cleanup or not isinstance(count,int) or count<2:
            raise ValueError("Invalid AT4 moving side search reservation")
        original=self.remaining()
        self.end=max(self.end,min(self.started+1800.,self.clock()+max(350.,min(600.,2.*count+60.))))
        return original,self.remaining()

    def reserve_collision_samples(self,count):
        """Budget actual dense checks, retaining cleanup and a bounded ceiling."""
        if self.cleanup or not isinstance(count,int) or count<0:
            raise ValueError("Invalid AT4 collision sample reservation")
        original=self.remaining()
        # Scene placement/readback, state validity, final model check and cleanup.
        self.end=max(self.end,min(self.started+1800.,self.clock()+51.+.65*count))
        return original,self.remaining()

    def remaining(self):
        if self.cleanup:
            return float("inf")
        remaining=self.end-self.clock()
        if remaining<=0:
            raise BudgetExceeded("AT4 analysis time budget reached; no partial export. Restoring the original scene.")
        return remaining

    def check(self):
        self.remaining()


def _pose_message(matrix, pose):
    pose.position.x,pose.position.y,pose.position.z=map(float,matrix[:3,3])
    pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w=map(
        float,Rotation.from_matrix(matrix[:3,:3]).as_quat())
    return pose


def move_message(previous, old_target, target, message_type, *, previous_to_base=None):
    """Move an already verified mesh without uploading/rebuilding its shapes."""
    msg=message_type()
    if not hasattr(msg,"pose") or not hasattr(previous,"pose") or not hasattr(msg,"MOVE"):
        return None  # older messages: original full ADD path
    msg.id=MESH_ID
    msg.header.frame_id=FRAME
    msg.operation=msg.MOVE
    # Preserve the actual live mesh-local transform and vertex ordering.
    # Only change the object pose by the verified product-frame delta.
    # An execution caller may have verified a non-identity header frame.
    # The default preserves the original analysis behavior exactly.
    frame=np.eye(4) if previous_to_base is None else rigid(previous_to_base)
    transform=rigid(target@np.linalg.inv(old_target)@frame@pose_matrix(previous.pose))
    _pose_message(transform,msg.pose)
    return msg


def background_fingerprint(scene):
    """Same background hash, without serializing the discarded product mesh.

    Product geometry is independently checked by Session.check_product at
    every placement/verification. Retain metadata validity checks and the
    original ACM, other-object, octomap, attached-body and state checks.
    """
    product=product_object(scene)  # preserves duplicate-ID rejection
    if product is None:
        return Session.fingerprint(scene)
    metadata=copy.copy(product)
    meshes=[]
    for mesh in product.meshes:
        # The precise vertices/triangles are validated separately, using the
        # unchanged geometric comparison, at every sample.
        m=copy.copy(mesh)
        m.vertices=[]
        m.triangles=[]
        meshes.append(m)
    metadata.meshes=meshes
    json.dumps(_scene_fields(metadata),sort_keys=True,separators=(",",":"),allow_nan=False)
    view=copy.copy(scene)
    view.world=copy.copy(scene.world)
    view.world.collision_objects=[o for o in scene.world.collision_objects if o.id!=MESH_ID]
    return Session.fingerprint(view)


class MovingScene(Session):
    def __init__(self,node,vertices,faces,base,budget):
        self.budget=budget
        self.previous_target=None
        self.moves=0
        self.adds=0
        self.pose_move_supported=True
        super().__init__(node,vertices,faces,base)

    def call(self,client,request):
        import rclpy
        remaining=self.budget.remaining()
        # Never launch a scene mutation when its normal service timeout
        # would run past our analysis budget. A late apply could otherwise
        # race scene restoration. Read-only calls can use the remaining time.
        mutation=client.srv_name==self.namespace+"/apply_planning_scene"
        if mutation and remaining<21.:
            raise BudgetExceeded("AT4 budget too short for another scene update; restoring original scene")
        if not client.wait_for_service(timeout_sec=min(6.,remaining)):
            self.budget.check()
            raise RuntimeError(f"Service unavailable: {client.srv_name}")
        future=client.call_async(request)
        timeout=15. if mutation else min(15.,self.budget.remaining())
        rclpy.spin_until_future_complete(self.node,future,timeout_sec=timeout)
        self.budget.check()
        if not future.done() or future.result() is None:
            raise RuntimeError(f"Service timeout: {client.srv_name}")
        return future.result()

    def discover_graph_mode(self, *, allow_missing=True, budget_check=None):
        return super().discover_graph_mode(allow_missing=allow_missing,
                                            budget_check=self.budget.check)

    def verify_fake(self):
        # The original startup verification establishes the full URDF and
        # exact identity frames. Fake hardware retains the original checks.
        if self.runtime_mode!="hardware_free":
            return super().verify_fake()
        import rclpy
        from rcl_interfaces.srv import GetParameters
        from rcl_interfaces.msg import ParameterType
        mode=self.discover_graph_mode(budget_check=self.budget.check)
        if mode is None:
            raise RuntimeError("AT4 cannot identify the verified Robot 1 planning runtime")
        if mode!=self.runtime_mode:
            raise RuntimeError("AT4 planning runtime changed during analysis")
        # Independent read-only requests, dispatched together. Exact strings
        # must match the already fully validated URDFs; no cached live answer.
        calls=[]
        for name in ("move_group",*OFFLINE_PUBLISHERS):
            client=self.model_clients[name]
            if not client.wait_for_service(timeout_sec=min(6.,self.budget.remaining())):
                self.budget.check()
                raise RuntimeError(f"Service unavailable: {client.srv_name}")
            req=GetParameters.Request()
            req.names=["robot_description"]
            calls.append((client,client.call_async(req)))
        models=[]
        for client,future in calls:
            rclpy.spin_until_future_complete(self.node,future,timeout_sec=min(15.,self.budget.remaining()))
            self.budget.check()
            response=future.result() if future.done() else None
            if response is None:
                raise RuntimeError(f"Service timeout: {client.srv_name}")
            values=response.values
            if len(values)!=1 or values[0].type!=ParameterType.PARAMETER_STRING:
                raise RuntimeError("AT4 cannot verify live robot_description")
            models.append(values[0].string_value)
        if models!=self.offline_models:
            raise RuntimeError("Hardware-free Robot 1 model changed during AT4")
        if self.discover_graph_mode(allow_missing=False,budget_check=self.budget.check)!=mode:
            raise RuntimeError("Robot 1 planning graph changed during AT4 verification")

    fingerprint=staticmethod(background_fingerprint)

    def pose_move_message(self, previous, old, target, message_type):
        return move_message(previous,old,target,message_type)

    def place(self,matrix):
        from moveit_msgs.msg import CollisionObject
        self.verify_fake()
        t=rigid(matrix)
        live=self.read()
        self.check_background(live)
        previous=product_object(live)
        old=self.target if self.target is not None else self.base
        if self.target is not None or self.original_product is not None:
            self.check_product(previous,old)
        elif previous is not None:
            raise RuntimeError("Unexpected external product appeared")
        if previous is not None and np.allclose(t,old,atol=1e-10,rtol=0):
            self.target=t
            self.verify()
            return
        message=(self.pose_move_message(previous,old,t,CollisionObject)
                 if previous is not None and self.pose_move_supported else None)
        if message is None:
            message=self.build(t)
            self.adds+=1
        else:
            self.moves+=1
        self.previous_target=old.copy() if previous is not None else None
        self.dirty=True
        self.target=t
        try:
            self.apply(message)
        except RuntimeError as exc:
            if message.operation!=getattr(CollisionObject,"MOVE",None) or str(exc)!="MoveIt rejected the product scene change":
                raise
            # Some older MoveIt versions reject MOVE. Full ADD is safe only
            # after re-verifying that the original product/scene stayed intact.
            self.verify_fake()
            unchanged=self.read()
            self.check_background(unchanged)
            self.check_product(product_object(unchanged),old)
            self.pose_move_supported=False
            self.adds+=1
            self.apply(self.build(t))
        self.verify()  # same complete model/background/mesh verification
        self.previous_target=None

    def restore(self):
        # Cleanup is mandatory even if the time budget or service expires.
        self.budget.cleanup=True
        if self.dirty and self.previous_target is not None:
            # A timed-out MOVE may or may not have applied. Restore only a
            # scene matching one of our two known CAD poses, never a stranger.
            self.verify_fake()
            live=self.read()
            self.check_background(live)
            obj=product_object(live)
            if obj is not None:
                try:
                    self.check_product(obj,self.target)
                except RuntimeError:
                    self.check_product(obj,self.previous_target)
                    self.target=self.previous_target
        return super().restore()

