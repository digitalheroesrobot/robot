cd ~/openarmx_ws/src/openarmx_ros2/openarmx_bimanual_moveit_config

python3 - <<'PY'
from pathlib import Path
import shutil

# ------------------------------------------------------------
# Files
# ------------------------------------------------------------

wrapper = Path("config/openarmx_bimanual.urdf.xacro")
srdf = Path("config/openarmx_bimanual.srdf")
sensors = Path("config/sensors_3d.yaml")
launch = Path("launch/demo_sim.launch.py")

files = [wrapper, srdf, sensors, launch]

for path in files:
    if not path.is_file():
        raise FileNotFoundError(path)

    backup = path.with_suffix(path.suffix + ".bak")
    shutil.copy2(path, backup)
    print(f"Backup: {backup}")

# ------------------------------------------------------------
# 1. URDF wrapper
# ------------------------------------------------------------

text = wrapper.read_text()

old_name = 'name="openarmx_bimanual"'
new_name = 'name="openarmx"'

assert text.count(old_name) == 1
text = text.replace(old_name, new_name)

old_base = '''    <link name="base_link"/>
    <joint name="world_to_pedestal" type="fixed">
        <parent link="world"/>
        <child link="base_link"/>
        <origin xyz="0.0 0.0 0.0" rpy="0.0 0.0 0.0"/>
    </joint>
'''

assert text.count(old_base) == 1
text = text.replace(old_base, "")

wrapper.write_text(text)
print("Updated:", wrapper)

# ------------------------------------------------------------
# 2. SRDF end effectors
# ------------------------------------------------------------

text = srdf.read_text()

old_left = (
    '<end_effector name="left_ee" '
    'parent_link="openarmx_left_hand" group="left_gripper"/>'
)

new_left = (
    '<end_effector name="left_ee" '
    'parent_link="openarmx_left_hand" '
    'group="left_gripper" parent_group="left_arm"/>'
)

old_right = (
    '<end_effector name="right_ee" '
    'parent_link="openarmx_right_hand" group="right_gripper"/>'
)

new_right = (
    '<end_effector name="right_ee" '
    'parent_link="openarmx_right_hand" '
    'group="right_gripper" parent_group="right_arm"/>'
)

assert text.count(old_left) == 1
assert text.count(old_right) == 1

text = text.replace(old_left, new_left)
text = text.replace(old_right, new_right)

srdf.write_text(text)
print("Updated:", srdf)

# ------------------------------------------------------------
# 3. Disable placeholder 3D sensors
# ------------------------------------------------------------

text = sensors.read_text()

assert "sensors:" in text

sensors.write_text(
    "# 3D sensors are disabled for the camera-free simulation.\n"
    "sensors: []\n"
)

print("Updated:", sensors)

# ------------------------------------------------------------
# 4. Active simulation launch
# ------------------------------------------------------------

text = launch.read_text()

old_builder = '''    moveit_config = MoveItConfigsBuilder(
        "openarmx_bimanual", package_name="openarmx_bimanual_moveit_config"
    ).to_moveit_configs()
'''

new_builder = '''    moveit_config = (
        MoveItConfigsBuilder(
            "openarmx_bimanual",
            package_name="openarmx_bimanual_moveit_config",
        )
        .robot_description(mappings={"bimanual": "true"})
        .to_moveit_configs()
    )
'''

assert text.count(old_builder) == 1

text = text.replace(old_builder, new_builder)

launch.write_text(text)
print("Updated:", launch)

print("\nAll four configuration changes completed.")
PY






================Build==============
cd ~/openarmx_ws

source /opt/ros/humble/setup.bash

echo "========== PYTHON SYNTAX =========="
python3 -m py_compile \
    src/openarmx_ros2/openarmx_bimanual_moveit_config/launch/demo_sim.launch.py

echo "Syntax check: PASS"

echo
echo "========== BUILD =========="

colcon build --symlink-install
source ~/openarmx_ws/install/setup.bash



===============================================================
source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash
source ~/openarmx_ws/src/openarmx_tools/install/setup.bash
cd ~/openarmx_ws/src/openarmx_ros2/openarmx_bimanual_moveit_config
unset GTK_PATH
bash run_bimanual_moveit_sim.sh

bash /home/ubuntu/openarmx_ws/src/openarmx_ros2/openarmx_bimanual_moveit_config/run_bimanual_moveit_with_can2.0.sh

# bash run_bimanual_moveit_with_can2.0.sh

=============================================================
Read all motor statuses and verify joint angles.


lsusb
ip -details link show
lsusb
sudo ip link set can0 down
sudo ip link set can0 type can bitrate 1000000
sudo ip link set can0 up

sudo ip link set can1 down
sudo ip link set can1 type can bitrate 1000000
sudo ip link set can1 up

ip -details link show can0
ip -details link show can1


USB CAN adapter
      ↓
Linux can0 / can1
      ↓
OpenArmX CAN library
      ↓
Read motor status
      ↓
Verify all 14 arm motors
      ↓
ROS 2 hardware interface
      ↓
Single-joint movement

# Install
cd ~/openarmx_ws
colcon build --packages-select openarmx_bimanual_moveit_config
source install/setup.bash


python3 -m pip install --user openarmx-arm-driver==1.3.3 pinocchio
## Run (examples)
conda deactivate
```bash
# real robot, one key run script
bash /home/ubuntu/openarmx_ws/src/openarmx_ros2/openarmx_bimanual_moveit_config/run_bimanual_moveit_with_can2.0.sh


# Simulation mode
source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash
cd ~/openarmx_ws/src/openarmx_ros2/openarmx_bimanual_moveit_config
unset GTK_PATH
bash run_bimanual_moveit_sim.sh

source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash
cd ~/openarmx_ws/src/openarmx_ros2/openarmx_bimanual_moveit_config
unset GTK_PATH
bash /home/ubuntu/openarmx_ws/src/openarmx_ros2/openarmx_bimanual_moveit_config/run_bimanual_moveit_with_can2.0.sh
```



# GET Position
source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash
source ~/openarmx_ws/src/openarmx_tools/install/setup.bash

ros2 run tf2_ros tf2_echo world openarmx_right_hand
ros2 run tf2_ros tf2_echo world openarmx_body_link0
ros2 run tf2_ros tf2_echo world world
ros2 run tf2_tools view_frames

## In ROS 2, TF is the system that tracks the position and orientation of different parts of a robot relative to one another.
Think of your OpenArmX as a collection of coordinate systems:
- world: global reference coordinate system.
- openarmx_body_link0: robot body coordinate system.
- openarmx_right_link1 through openarmx_right_link7: right-arm coordinate systems.
- openarmx_right_hand: right-gripper coordinate system.
Each coordinate system has:
- Translation: X, Y, Z position.
- Rotation: orientation around X, Y, Z axes.

| Axis | Position (meters) | Meaning |
|---|---:|---|
| X | -0.001 | Almost zero |
| Y | -0.170 | 17 cm in negative Y |
| Z | 0.137 | 13.7 cm above the world origin |

These coordinates are relative to world.

use openarmx_body_link0 as the main manipulation reference, world for the environment, and camera optical frames for YOLO/RGB-D measurements.


                 world
                   |
          openarmx_body_link0
                   |
          +--------+--------+
          |                 |
       Right Arm         Left Arm
          |
   openarmx_right_hand
          |
   openarmx_right_hand_tcp
          |
       Grasp target


       | Item | Measurement |
|---|---:|
| Robot-to-box centre distance | 150 mm |
| Box X (front-to-back) | 175 mm |
| Box Y (left-to-right) | 235 mm |
| Box Z (height) | 110 mm |
| Cup top diameter | 90 mm |
| Cup bottom diameter | 54 mm |
| Cup horizontal position | Centre of box |

ros2 topic info /planning_scene --verbose
ros2 topic info /monitored_planning_scene --verbose
ros2 topic info /collision_object --verbose
ros2 interface show moveit_msgs/msg/CollisionObject

/usr/bin/python3 -c "import rclpy; from moveit_msgs.msg import CollisionObject; from shape_msgs.msg import Mesh; print('ROS 2 message imports OK')"


source /opt/ros/humble/setup.bash
/usr/bin/python3 ~/codeking/openarmx/openarmx_ros2/scripts/add_cup_scene.py


source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash
ros2 action list | grep -E 'move_action|execute_trajectory'

| Component | Configuration |
|---|---|
| Right arm planning group | `right_arm` |
| Right arm joints | `openarmx_right_joint1`–`joint7` |
| Right gripper group | `right_gripper` |
| Gripper joint | `openarmx_right_finger_joint1` |
| End-effector name | `right_ee` |
| End-effector parent link | `openarmx_right_hand` |
| Gripper open position | `0.044` |
| Gripper closed position | `0.0` |

| Joint | Maximum velocity |
|---|---:|
| Joint 1 | 16.7547 rad/s |
| Joint 2 | 16.7547 rad/s |
| Joint 3 | 5.4454 rad/s |
| Joint 4 | 5.4454 rad/s |
| Joint 5 | 20.9439 rad/s |
| Joint 6 | 20.9439 rad/s |
| Joint 7 | 20.9439 rad/s |


Planning pipeline: ompl
Planning plugin: ompl_interface/OMPLPlanner
RRTConnect planner type: geometric::RRTConnect\

| Setting | Runtime result |
|---|---|
| Default pipeline | `ompl` |
| Planning plugin | `ompl_interface/OMPLPlanner` |
| RRTConnect type | `geometric::RRTConnect` |
| RRTConnect range | `0.0` |
| Available pipelines | OMPL, Pilz, CHOMP |

| Component | URDF definition |
|---|---|
| TCP frame | `openarmx_right_hand_tcp` |
| TCP parent | `openarmx_right_hand` |
| Right finger joint | `openarmx_right_finger_joint1` |
| Left finger joint | `openarmx_right_finger_joint2` |
| Joint type | Prismatic |
| Closing axis | Y |
| Maximum opening | 0.044 m |
| Minimum opening | 0.000 m |
| Finger offset | ±0.006 m in Y |
| Finger Z offset | 0.015 m |

| Mesh | X | Y | Z |
|---|---:|---:|---:|
| `finger.stl` | 60.97 mm | 34.82 mm | 94.92 mm |
| `hand.stl` | 57.00 mm | 168.12 mm | 16.00 mm |

(base) ubuntu@ubuntu-server:~/codeking/openarmx/openarmx_ros2$ source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash

ros2 topic echo --once /display_planned_path

source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash

mkdir -p ~/openarmx_trajectories/right_arm

ros2 topic echo --once /display_planned_path \
  > ~/openarmx_trajectories/right_arm/right_arm_plan_001.yaml

  sudo apt install \
  ros-humble-moveit-task-constructor-core \
  ros-humble-moveit-task-constructor-msgs \
  ros-humble-moveit-task-constructor-visualization \
  ros-humble-moveit-task-constructor-capabilities

source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash
source ~/openarmx_ws/src/openarmx_tools/install/setup.bash
cd ~/openarmx_ws/src/openarmx_ros2/openarmx_bimanual_moveit_config
unset GTK_PATH
bash run_bimanual_moveit_sim.sh



source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash

ros2 launch openarmx_bimanual_moveit_config demo.launch.py can_fd:=false

bash /home/ubuntu/openarmx_ws/src/openarmx_ros2/openarmx_bimanual_moveit_config/run_bimanual_moveit_with_can2.0.sh


source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash

ros2 run openarmx_pick_place add_cup_scene


source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash

ros2 run openarmx_pick_place mtc_cup_pick_place

ros2 launch openarmx_pick_place \
  mtc_cup_pick_place.launch.py execute:=true



cd ~/openarmx_ws
source /opt/ros/humble/setup.bash

colcon build --packages-select openarmx_pick_place \
  --event-handlers console_direct+

source ~/openarmx_ws/install/setup.bash



sudo apt update
sudo apt upgrade -y
sudo apt install -y \
    git \
    cmake \
    build-essential \
    libusb-1.0-0-dev \
    libssl-dev \
    libgtk-3-dev \
    pkg-config


git clone https://github.com/IntelRealSense/librealsense.git
cd librealsense


mkdir build
cd build

cmake .. \
    -DBUILD_EXAMPLES=true \
    -DBUILD_GRAPHICAL_EXAMPLES=true

make -j$(nproc)

sudo make install

A to Micro B Cables

sudo apt install apt-transport-https
sudo mkdir -p /etc/apt/keyrings

curl -sSf https://librealsense.realsenseai.com/Debian/librealsenseai.asc | \
sudo gpg --dearmor -o /etc/apt/keyrings/librealsenseai.gpg

echo "deb [signed-by=/etc/apt/keyrings/librealsenseai.gpg] https://librealsense.realsenseai.com/Debian/apt-repo $(lsb_release -cs) main" | \
sudo tee /etc/apt/sources.list.d/librealsense.list

sudo apt update

sudo apt install librealsense2-dkms librealsense2-utils librealsense2-dev

(base) ubuntu@ubuntu-server:~/openarmx_ws/src$ uname -r
6.8.0-149-generic
(base) ubuntu@ubuntu-server:~/openarmx_ws/src$ dkms status
librealsense2-dkms/1.3.33, 6.8.0-149-generic, x86_64: installed
(base) ubuntu@ubuntu-server:~/openarmx_ws/src$ 

modinfo uvcvideo | grep -E 'filename|version'
rs-enumerate-devices
realsense-viewer