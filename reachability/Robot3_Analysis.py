"""Disposable, localhost-only Robot 2/3 analysis runtime; never starts controllers."""
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

NAMESPACE = '/robot3'
BASE = 'openarmx_robot3_body_link0'
TIP = 'openarmx_robot3_left_hand_tcp'
JOINTS = [f'openarmx_robot3_left_joint{i}' for i in range(1, 8)]
PUBLISHERS = ('robot3_reachability_joint_state_publisher', 'robot3_reachability_robot_state_publisher')


def verify_model(description, robot_name="robot3"):
    if robot_name not in ("robot2","robot3"): raise ValueError("Unsupported scoped robot")
    base=f"openarmx_{robot_name}_body_link0"
    tip=f"openarmx_{robot_name}_left_hand_tcp"
    joints=[f"openarmx_{robot_name}_left_joint{i}" for i in range(1,8)]
    import xml.etree.ElementTree as ET
    root = ET.fromstring(description)
    if (root.tag != 'robot' or root.get('name') != f'openarmx_{robot_name}'
            or not {base, tip} <= {x.get('name') for x in root.findall('link')}
            or not set(joints) <= {x.get('name') for x in root.findall('joint')}
            or any(x.tag.rsplit('}', 1)[-1] in ('ros2_control', 'hardware') for x in root.iter())):
        raise RuntimeError(f'Expected the hardware-free {robot_name} V10_1 model')


def graph(node, namespace=NAMESPACE):
    return dict(move_group_count=node.get_node_names_and_namespaces().count(('move_group', namespace)),
                services=sorted(n for n, _ in node.get_service_names_and_types()))


def main(robot_name="robot3"):
    if robot_name not in ("robot2","robot3"): raise ValueError("Unsupported scoped robot")
    namespace="/"+robot_name
    probe_name=robot_name+"_analysis_probe"
    # Disjoint pools prevent cross-robot discovery/launch collisions.
    domains=range(60,80) if robot_name=="robot2" else range(80,100)
    # Pick a dedicated local DDS domain, different from the painting app's.
    # Use an advisory lock across application instances and reject any occupied graph.
    host_domain = int(os.environ.get('ROS_DOMAIN_ID', '0'))
    for key in ('ROS_DISCOVERY_SERVER', 'ROS_STATIC_PEERS', 'ROS_AUTOMATIC_DISCOVERY_RANGE',
                'FASTDDS_DEFAULT_PROFILES_FILE', 'FASTRTPS_DEFAULT_PROFILES_FILE', 'CYCLONEDDS_URI'):
        os.environ.pop(key, None)
    os.environ['ROS_LOCALHOST_ONLY'] = '1'
    os.environ['OPENARMX_ANALYSIS_ROBOT'] = robot_name
    os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.signals import SignalHandlerOptions
    from contextlib import contextmanager
    @contextmanager
    def probe(domain):
        context=Context()
        rclpy.init(context=context,domain_id=domain,signal_handler_options=SignalHandlerOptions.NO)
        node=rclpy.create_node(probe_name,context=context)
        executor=SingleThreadedExecutor(context=context); executor.add_node(node)
        try: yield node,executor
        finally: executor.shutdown(); node.destroy_node(); context.shutdown()
    lock = None
    launch = child = None
    stopping = False
    stop_file = Path(sys.argv[5]) if len(sys.argv)==6 and Path(sys.argv[1]).name=="ATX_Pose_Feasibility.py" else None
    if len(sys.argv)==3 and Path(sys.argv[1]).name in (f"{robot_name.capitalize()}_Stationary.py","AT4_Simulation.py","AT5_Simulation.py"):
        stop_file=Path(sys.argv[2])/"stop"
    def stopped(): return stopping or (stop_file is not None and stop_file.exists())
    def cancel(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    def shutdown(p):
        if p is None or p.poll() is not None: return
        os.killpg(p.pid, signal.SIGTERM)
        try: p.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL); p.wait()
    try:
        for domain in domains:
            if domain == host_domain: continue
            candidate = open(f'/tmp/openarmx-{robot_name}-analysis-{os.getuid()}-{domain}.lock', 'a')
            try: fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError: candidate.close(); continue
            os.environ['ROS_DOMAIN_ID'] = str(domain)
            with probe(domain) as (node,executor):
                deadline = time.monotonic()+2
                while time.monotonic()<deadline and not stopped(): executor.spin_once(timeout_sec=.1)
                occupied = any(n != (probe_name, '/') for n in node.get_node_names_and_namespaces())
            if occupied: candidate.close(); continue
            lock = candidate; break
        if stopped(): return 130
        if lock is None: raise RuntimeError(f'No unused localhost {robot_name} analysis domain')
        print(f'[{robot_name.upper()}] Starting dedicated hardware-free MoveIt in domain {domain}', flush=True)
        launch = subprocess.Popen(['ros2','launch', 'openarmx_bimanual_moveit_config',f'{robot_name}_reachability.launch.py'],start_new_session=True)
        with probe(domain) as (node,executor):
            deadline = time.monotonic()+65
            needed = {namespace+s for s in ('/move_group/get_parameters','/get_planning_scene','/apply_planning_scene','/check_state_validity','/compute_ik','/compute_cartesian_path','/plan_kinematic_path')}
            while not stopped() and time.monotonic()<deadline and launch.poll() is None:
                executor.spin_once(timeout_sec=.2)
                g=graph(node,namespace)
                if g['move_group_count']>1: raise RuntimeError(f'Duplicate {robot_name} MoveIt nodes')
                if g['move_group_count']==1 and needed<=set(g['services']): break
            else:
                if stopped(): return 130
                raise RuntimeError(f'{robot_name} MoveIt startup failed or timed out; rebuild the MoveIt package')
        child = subprocess.Popen([sys.executable, '-u', *sys.argv[1:]], start_new_session=True)
        while child.poll() is None and not stopping and launch.poll() is None: time.sleep(.1)
        if stopped(): return 130
        if child.poll() is None: raise RuntimeError(f'{robot_name} MoveIt exited during analysis')
        return child.returncode
    finally:
        shutdown(child); shutdown(launch)
        if lock is not None: lock.close()


if __name__ == '__main__':
    sys.exit(main())
