"""Robot 3 scoped ATX scene adapter. No Robot 1 service or frame is used."""
import numpy as np
from AT3_Scene import Session, check_offline_models, check_analysis_initial_product
from AT4_Scene import MovingScene, AnalysisBudget, move_message
from Robot3_Analysis import BASE, JOINTS, NAMESPACE, PUBLISHERS, verify_model


class Robot3Scene(MovingScene):
    frame = BASE
    namespace = NAMESPACE
    call = Session.call
    fingerprint = staticmethod(Session.fingerprint)

    def __init__(self,node,vertices,faces,base,budget=None):
        super().__init__(node,vertices,faces,base,budget or AnalysisBudget(float('inf')))

    def check_initial_product(self):
        check_analysis_initial_product(self,'Robot 3 ATX')

    def pose_move_message(self,previous,old,target,message_type):
        msg=move_message(previous,old,target,message_type)
        if msg is not None: msg.header.frame_id=BASE
        return msg

    @staticmethod
    def arm_state(scene):
        js=scene.robot_state.joint_state
        if len(js.name)!=len(js.position) or len(set(js.name))!=len(js.name):
            raise RuntimeError('Invalid Robot 3 planning state')
        q=np.asarray([js.position[list(js.name).index(j)] for j in JOINTS],float)
        if not np.isfinite(q).all(): raise RuntimeError('Invalid Robot 3 joints')
        return q

    def graph_mode(self):
        from rclpy.action.graph import get_action_server_names_and_types_by_node
        nodes=self.node.get_node_names_and_namespaces()
        if any(n=='controller_manager' for n,_ in nodes):
            raise RuntimeError('Controller found in Robot 3 analysis domain')
        for name,ns in nodes:
            if name=='move_group' and ns!=NAMESPACE:
                raise RuntimeError('Unexpected MoveIt in Robot 3 analysis domain')
        counts=[nodes.count((n,NAMESPACE)) for n in ('move_group',*PUBLISHERS)]
        if any(c>1 for c in counts): raise RuntimeError('Duplicate Robot 3 analysis nodes')
        if counts!=[1,1,1]: return None
        publishers=[(p.node_name,p.node_namespace) for p in self.node.get_publishers_info_by_topic(NAMESPACE+'/joint_states')]
        if publishers!=[(PUBLISHERS[0],NAMESPACE)]: return None
        for name,ns in set(nodes):
            for _,types in (*self.node.get_service_names_and_types_by_node(name,ns),
                           *get_action_server_names_and_types_by_node(self.node,name,ns)):
                if any(t.startswith('controller_manager_msgs/srv/') or 'FollowJointTrajectory' in t for t in types):
                    raise RuntimeError('Controller server in Robot 3 analysis domain')
        if sorted(nodes)!=sorted(self.node.get_node_names_and_namespaces()): return None
        return 'hardware_free'

    def verify_fake(self):
        if self.discover_graph_mode()!='hardware_free':
            raise RuntimeError('Dedicated Robot 3 hardware-free runtime unavailable')
        models=[self.read_description(n) for n in ('move_group',*PUBLISHERS)]
        for model in models: verify_model(model)
        frames=check_offline_models(models,frame=BASE,joints=JOINTS)
        if self.runtime_mode is not None and models!=self.offline_models:
            raise RuntimeError('Robot 3 model changed during ATX')
        if self.discover_graph_mode(allow_missing=False)!='hardware_free':
            raise RuntimeError('Robot 3 graph changed during ATX')
        self.offline_models=models
        self.identity_frames=frames
        self.runtime_mode='hardware_free'
