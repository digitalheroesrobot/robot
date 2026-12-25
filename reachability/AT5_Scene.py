"""AT5-only scene verification acceleration; never cache collision results."""
import numpy as np
from AT3_Scene import rigid, pose_matrix, product_object, compare_meshes
from AT4_Scene import BudgetExceeded


def at5_scene_class(base):
    class FastAT5Scene(base):
        def call(self,client,request):
            try:
                return super().call(client,request)
            except BudgetExceeded as exc:
                # Inherited scene mutation guard still requires its entire
                # service timeout before dispatch; only the stage name changes.
                raise BudgetExceeded(str(exc).replace("AT4 ","AT5 ",1)) from exc

        def check_product(self,obj,matrix):
            # Same geometry/frame/primitive checks as AT3_Scene.check_product.
            if (obj is None or obj.header.frame_id not in self.identity_frames
                    or len(obj.meshes)!=1 or len(obj.mesh_poses)!=1
                    or obj.primitives or obj.planes or getattr(obj,"subframe_names",[])):
                raise RuntimeError("Product collision geometry/frame cannot be verified")
            mesh=obj.meshes[0]
            # Byte equality, not a hash or a cached state/validity answer.
            # Every fresh read still verifies the current world transform,
            # transformed coordinates and all triangle connectivity.
            try:
                from rclpy.serialization import serialize_message
                encoded=bytes(serialize_message(mesh))
            except (ImportError,TypeError,ValueError,RuntimeError):
                encoded=None
            cached=getattr(self,"_at5_mesh_arrays",None)
            if encoded is not None and cached is not None and encoded==cached[0]:
                v,f=cached[1:]
                self.at5_mesh_hits=getattr(self,"at5_mesh_hits",0)+1
            else:
                v=np.asarray([[p.x,p.y,p.z] for p in mesh.vertices],float)
                f=np.asarray([list(t.vertex_indices) for t in mesh.triangles],int)
            pose=pose_matrix(obj.mesh_poses[0])
            if hasattr(obj,"pose"):pose=pose_matrix(obj.pose)@pose
            expected=self.vertices@matrix[:3,:3].T+matrix[:3,3]
            actual=v@pose[:3,:3].T+pose[:3,3]
            ok,reason=compare_meshes(actual,f,expected,self.faces)
            if not ok:
                raise RuntimeError("Product collision geometry does not match selected CAD/pose: "+reason)
            if encoded is not None:self._at5_mesh_arrays=(encoded,v,f)

        def verified_read(self):
            """Overlap independent fresh scene and model reads at ONE checkpoint.

            No mutation or validity call occurs until both have succeeded.
            The existing verify_fake() retains both graph scans and fresh
            model checks. Service errors and cleanup behavior remain fatal.
            """
            import rclpy
            from moveit_msgs.msg import PlanningSceneComponents as C
            from moveit_msgs.srv import GetPlanningScene
            remaining=self.budget.remaining()
            if not self.get_client.wait_for_service(timeout_sec=min(6.,remaining)):
                self.budget.check()
                raise RuntimeError(f"Service unavailable: {self.get_client.srv_name}")
            req=GetPlanningScene.Request()
            req.components.components=(C.ROBOT_STATE|C.ROBOT_STATE_ATTACHED_OBJECTS|
                C.WORLD_OBJECT_GEOMETRY|C.ALLOWED_COLLISION_MATRIX|C.TRANSFORMS|C.OCTOMAP|
                C.LINK_PADDING_AND_SCALING)
            future=self.get_client.call_async(req)
            try:
                self.verify_fake()
                rclpy.spin_until_future_complete(self.node,future,timeout_sec=min(15.,self.budget.remaining()))
                self.budget.check()
                response=future.result() if future.done() else None
                if response is None:raise RuntimeError(f"Service timeout: {self.get_client.srv_name}")
                return response.scene
            finally:
                if not future.done():future.cancel()

        def verify(self):
            live=self.verified_read()
            self.check_background(live)
            self.check_product(product_object(live),self.target)

        def place(self,matrix):
            # Same AT4 pose-only transaction and mandatory pre/post checks.
            from moveit_msgs.msg import CollisionObject
            t=rigid(matrix)
            live=self.verified_read()
            self.check_background(live)
            previous=product_object(live)
            old=self.target if self.target is not None else self.base
            if self.target is not None or self.original_product is not None:
                self.check_product(previous,old)
            elif previous is not None:
                raise RuntimeError("Unexpected external product appeared")
            if previous is not None and np.array_equal(t,old):
                # No scene mutation between these checkpoints; current read
                # has already verified the exact requested pose. The separate
                # post-validity verification is still mandatory.
                self.target=t
                return
            message=(self.pose_move_message(previous,old,t,CollisionObject)
                     if previous is not None and self.pose_move_supported else None)
            if message is None:
                message=self.build(t);self.adds+=1
            else:self.moves+=1
            self.previous_target=old.copy() if previous is not None else None
            self.dirty=True;self.target=t
            try:
                self.apply(message)
            except RuntimeError as exc:
                if (message.operation!=getattr(CollisionObject,"MOVE",None)
                        or str(exc)!="MoveIt rejected the product scene change"):raise
                unchanged=self.verified_read()
                self.check_background(unchanged)
                self.check_product(product_object(unchanged),old)
                self.pose_move_supported=False;self.adds+=1
                self.apply(self.build(t))
            self.verify()
            self.previous_target=None
    return FastAT5Scene
