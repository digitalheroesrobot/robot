# OpenArmX Position Reachability Maps

This is an isolated, position-only reachability analysis tool. It does not modify CSV execution, MoveIt planning, conveyor sequencing, collision settings, Control Station pages, or robot controllers.

## Method

The generator expands the robot Xacro descriptions used by the three-robot simulation, extracts each base-to-TCP chain and its URDF joint limits, samples the seven-dimensional joint space with a scrambled Sobol sequence, and evaluates forward kinematics in NumPy batches. TCP positions are accumulated into sparse 3D voxels.

- Robot 1: V10, openarmx_body_link0 to openarmx_left_hand_tcp.
- Robot 2: V10_1, openarmx_robot2_body_link0 to openarmx_robot2_left_hand_tcp.
- Robot 3: V10_1, openarmx_robot3_body_link0 to openarmx_robot3_left_hand_tcp.

Maps remain in each robot's own base frame. The existing TF tree places those frames in shared World coordinates for RViz display.

## Generate maps

Run after sourcing ROS 2 and the workspace:

    cd ~/openarmx_ws
    source /opt/ros/humble/setup.bash
    source install/setup.bash
    python3 openarmx-painting-robot/reachability/generate_position_maps.py --robot all --samples 524288 --voxel-size 0.02

Default output directory:

    ~/.local/share/OpenArmXControlStation/reachability_maps/

Generate one robot with --robot robot2. Use --voxel-size 0.01 for a finer 10 mm map after validating the initial 20 mm maps. Increase sample count only after benchmarking the operator PC.

## Display maps in existing three-robot RViz

Start the existing three-robot simulation first. Read its ROS domain number from the simulation toolbar/log, then run this in another terminal, replacing DOMAIN_ID with that number:

    cd ~/openarmx_ws
    source /opt/ros/humble/setup.bash
    source install/setup.bash
    export ROS_DOMAIN_ID=DOMAIN_ID
    python3 openarmx-painting-robot/reachability/publish_position_maps.py

The publisher uses the existing /paint_visualization MarkerArray display. It adds three separately named voxel markers and does not issue DELETEALL, so it does not erase the existing product marker or CSV trajectory markers. Robot 1 is blue, Robot 2 green, and Robot 3 orange.

## Interpretation and limitations

This first stage answers POSITION REACHABLE BY SAMPLED FK only. A voxel indicates that at least one sampled joint configuration placed the TCP in that voxel. It does not prove every point in the voxel is reachable. Low sample density can create false negatives; voxel quantization creates boundary uncertainty.

Orientation, spray direction, collision checking, singularity quality, joint-space dexterity, and continuous path feasibility are not evaluated. Do not label or use this map as a guarantee of paintability. Surface classification and conservative boundary refinement are separate follow-up stages.

Each NPZ stores the expanded-URDF SHA-256, robot/base/TCP identity, joint limits, voxel size, sample method/count, and sampling seed. Regenerate a robot map whenever its URDF, TCP definition, or joint limits change.
