"""Robot 2 isolated V10_1 planning runtime (no live controllers)."""
import sys
from Robot3_Analysis import main as _main, verify_model as _verify, graph as _graph

NAMESPACE="/robot2"
BASE="openarmx_robot2_body_link0"
TIP="openarmx_robot2_left_hand_tcp"
JOINTS=[f"openarmx_robot2_left_joint{i}" for i in range(1,8)]
PUBLISHERS=("robot2_reachability_joint_state_publisher","robot2_reachability_robot_state_publisher")

def verify_model(description):
    return _verify(description,"robot2")

def graph(node):
    return _graph(node,NAMESPACE)

def main():
    return _main("robot2")

if __name__=="__main__":
    sys.exit(main())
