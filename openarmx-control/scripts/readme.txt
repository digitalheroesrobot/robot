# Left arm -> HOME
python3 backhome.py --arm left --duration 5

# Right arm -> HOME
python3 backhome.py --arm right --duration 5


The gripper tip is likely approximately 95.42 mm from the openarmx_left_hand origin in the Z direction, about 15.42 mm farther forward than the existing 80 mm hand_tcp.


1. Calculation result
The average coordinate of the left-finger tip extracted within a 1 mm tolerance is as follows.
Item	Relative to the hand frame
X	-0.139 mm
Y	+0.508 mm
Z	+95.420 mm

An important observation is that the right-finger mesh is mirrored along the Y axis.
- Left finger: positioned on one side along the Y axis
- Right finger: positioned on the opposite side with Y-axis mirroring
- Both fingers have the same shape in the X and Z directions
- In the closed state, they form a left-right symmetric center
Therefore, the virtual Tool Tip at the center of the two finger tips can be defined as follows.
Geometric reference value
Virtual Spray Tip offset
\[
d=\begin{bmatrix}0\\0\\0.095420\end{bmatrix}\ \mathrm{m}
\]

Relative to the openarmx_left_hand origin, in the hand frame

The X value of -0.139 mm is effectively close to zero, and the Y value is 0 when left-right symmetry is applied.
2. Difference from the existing hand_tcp
Reference	Z distance from the hand origin
Existing hand_tcp	80.000 mm
Virtual Spray Tip	95.420 mm
Difference	15.420 mm


ros2 topic echo /joint_states --once

openarmx_left_hand
        |
        | 0.095420 m
        |
        v
Virtual Spray Tip


7. Practical development sequence for introducing MoveIt Servo
I recommend developing this project in the following sequence.
1. Phase 1 — Preserve the existing MoveIt system
   
   Preserve the validated structure: CSV → Robot Frame → Grouped Spray Planner → MoveIt → ExecuteTrajectory.
   Preserve the existing validation logic
2. Phase 2 — Install and configure MoveIt Servo
   
   Add a left_arm-specific Servo configuration based on the current MoveIt settings.
   - move_group_name: left_arm
   - End Effector: openarmx_left_hand
   - Joint feedback: /joint_states
   - Output: format compatible with the current controller
3. Phase 3 — Low-speed testing with RViz or a keyboard
   
   Before moving the real robot, verify the following in simulation or fake hardware.
   - X/Y/Z translation
   - Rotation
   - Command stop
   - Joint limits
   - Collision detection
4. Phase 4 — Connect to the real OpenArmX V10
   
   Connect Servo to the real controller. Test real motion only after verifying low velocity limits, a separate emergency stop, and command timeout stop behavior.
5. Phase 5 — Connect RealSense and MegaPose
   
   Receive the object pose from the camera, transform it into the Robot Frame, and convert the target error into Servo commands.
6. Phase 6 — Combine the CSV painting path with Servo
   
   Use the existing CSV as the base path and apply Servo correction only for object motion or surface-position changes detected by the camera.



ros2 run tf2_ros tf2_echo base_link openarmx_left_hand_tcp

Use J6/J7 as the preferred joints for orientation control, while moving J1~J5 when needed to maintain the nozzle-tip position.
Adjust the nozzle orientation with J6/J7 while all 7 DOF make corrections to keep the TCP from deviating from the target position or work surface.


Terminal 1 — ROS 2 and MoveIt

Your existing MoveIt and robot-driver sessions must already be running. Do not launch duplicate instances.

cd ~/openarmx_ws
source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash

ros2 launch openarmx_bimanual_moveit_config left_servo.launch.py


cd ~/openarmx_ws

source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash


cd src/openarmx-painting-robot/scene/scripts
python3 openarmx_csv_servo_player.py


source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash

cd ~/openarmx_ws/openarmx-painting-robot/scene/scripts

python3 openarmx_csv_servo_player.py --execute

source /opt/ros/humble/setup.bash

mkdir -p ~/trac_ik_ws/src
cd ~/trac_ik_ws/src

git clone https://github.com/rsx-utoronto/trac_ik_humble.git trac_ik

cd ~/trac_ik_ws

rosdep install \
  --from-paths src \
  --ignore-src \
  -r -y

colcon build \
  --packages-select trac_ik_lib trac_ik_kinematics_plugin



  ros2 param get /move_group \
  robot_description_kinematics.left_arm.kinematics_solver

ros2 param get /move_group \
  robot_description_kinematics.left_arm.solve_type

ros2 param get /move_group \
  robot_description_kinematics.left_arm.position_only_ik


# Select the configured application domain for manual ROS commands.
# Run from the workspace root; use "painting" instead of "control" if needed.
cd ~/openarmx_ws
ROS_DOMAIN_ID="$(python3 scripts/ros_network.py get control)" && export ROS_DOMAIN_ID
# Optional for local-only ROS discovery: export ROS_LOCALHOST_ONLY=1

echo "ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
echo "ROS_LOCALHOST_ONLY=$ROS_LOCALHOST_ONLY"
source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash



cd ~/openarmx_ws
colcon build --packages-select openarmx_bimanual_moveit_config --symlink-install
source install/setup.bash

/openarmx/target_path_markers
/openarmx/actual_path_markers