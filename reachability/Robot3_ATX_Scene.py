"""Robot 3 scoped ATX scene adapter. No Robot 1 service or frame is used."""
import numpy as np
from AT3_Scene import Session, check_offline_models, check_analysis_initial_product
from AT4_Scene import MovingScene, AnalysisBudget, move_message
from Robot3_Analysis import BASE, JOINTS, NAMESPACE, PUBLISHERS, verify_model


class Robot3Scene(MovingScene):
    frame = BASE
    namespace = NAMESPACE
    robot_name = "robot3"
    joints = JOINTS
    publishers = PUBLISHERS
    model_check = staticmethod(verify_model)
    call = Session.call
    fingerprint = staticmethod(Session.fingerprint)

    def __init__(self,node,vertices,faces,base,budget=None):
        super().__init__(node,vertices,faces,base,budget or AnalysisBudget(float('inf')))

    def check_initial_product(self):
        check_analysis_initial_product(self,self.robot_name+' ATX')

    def pose_move_message(self,previous,old,target,message_type):
        msg=move_message(previous,old,target,message_type)
        if msg is not None: msg.header.frame_id=self.frame
        return msg

    @classmethod
    def arm_state(cls,scene):
        js=scene.robot_state.joint_state
        if len(js.name)!=len(js.position) or len(set(js.name))!=len(js.name):
            raise RuntimeError(f'Invalid {cls.robot_name} planning state')
        q=np.asarray([js.position[list(js.name).index(j)] for j in cls.joints],float)
        if not np.isfinite(q).all(): raise RuntimeError(f'Invalid {cls.robot_name} joints')
        return q

    def graph_mode(self):
        from rclpy.action.graph import get_action_server_names_and_types_by_node
        nodes=self.node.get_node_names_and_namespaces()
        if any(n=='controller_manager' for n,_ in nodes):
            raise RuntimeError(f'Controller found in {self.robot_name} analysis domain')
        for name,ns in nodes:
            if name=='move_group' and ns!=self.namespace:
                raise RuntimeError(f'Unexpected MoveIt in {self.robot_name} analysis domain')
        counts=[nodes.count((n,self.namespace)) for n in ('move_group',*self.publishers)]
        if any(c>1 for c in counts): raise RuntimeError(f'Duplicate {self.robot_name} analysis nodes')
        if counts!=[1,1,1]: return None
        publishers=[(p.node_name,p.node_namespace) for p in self.node.get_publishers_info_by_topic(self.namespace+'/joint_states')]
        if publishers!=[(self.publishers[0],self.namespace)]: return None
        for name,ns in set(nodes):
            for _,types in (*self.node.get_service_names_and_types_by_node(name,ns),
                           *get_action_server_names_and_types_by_node(self.node,name,ns)):
                if any(t.startswith('controller_manager_msgs/srv/') or 'FollowJointTrajectory' in t for t in types):
                    raise RuntimeError(f'Controller server in {self.robot_name} analysis domain')
        if sorted(nodes)!=sorted(self.node.get_node_names_and_namespaces()): return None
        return 'hardware_free'

    def verify_fake(self):
        if self.discover_graph_mode()!='hardware_free':
            raise RuntimeError(f'Dedicated {self.robot_name} hardware-free runtime unavailable')
        models=[self.read_description(n) for n in ('move_group',*self.publishers)]
        for model in models: self.model_check(model)
        frames=check_offline_models(models,frame=self.frame,joints=self.joints)
        if self.runtime_mode is not None and models!=self.offline_models:
            raise RuntimeError(f'{self.robot_name} model changed during ATX')
        if self.discover_graph_mode(allow_missing=False)!='hardware_free':
            raise RuntimeError(f'{self.robot_name} graph changed during ATX')
        self.offline_models=models
        self.identity_frames=frames
        self.runtime_mode='hardware_free'
