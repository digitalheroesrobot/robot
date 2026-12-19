# How to install xdotool
```
sudo apt update
sudo apt install xdotool
```
## ROS 2 network settings (no UI)

The painting application and Control Station use separate ROS 2 Domain IDs.
All robots and ROS nodes launched for an application inherit its domain.
Defaults are painting **25**, Control Station **26**. Assign unused, distinct
IDs on the deployment's network; the supported configuration range is 0–101.

From the workspace root:

```bash
python3 scripts/ros_network.py show
python3 scripts/ros_network.py set --painting 40 --control 41
python3 scripts/ros_network.py get painting
```

The settings are saved to the ignored local file
`.openarmx_ros_network.json`, not to Git or the shell profile. Stop both
applications and their ROS launches safely while idle before changing IDs;
restart them after saving. Setting the IDs does not stop ROS processes or
change running sessions. Normal application launch commands are unchanged.
The application-assigned ID takes precedence over the terminal's inherited
`ROS_DOMAIN_ID`; other ROS environment settings are preserved.

For ROS CLI commands and independently started robots, source ROS and the
workspace, then explicitly select the appropriate application's domain:

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
python3 scripts/ros_network.py exec painting -- ros2 node list
python3 scripts/ros_network.py exec control -- ros2 node list
python3 scripts/ros_network.py exec painting -- ros2 launch openarmx_bimanual_moveit_config robot2_sim.launch.py
# In a separate terminal, with ROS and workspace sourced:
python3 scripts/ros_network.py exec painting -- ros2 launch openarmx_bimanual_moveit_config robot3_sim.launch.py
```

Do not start duplicate robot launches in the same domain. The painting
application retains its existing Robot 1 automatic startup behavior.
Control Station's ROS/RViz cleanup is scoped to its own workspace-marked
processes in its assigned domain; unowned processes in that domain are
reported rather than terminated. Stop those manually if needed. ROS domains
separate ROS discovery, not physical hardware, CAN interfaces, or network
security. Never operate the same physical robot concurrently from both apps.
