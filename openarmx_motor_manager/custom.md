ip -details -statistics link show can0
ip -details -statistics link show can1

Both have:
- 80 MHz CAN controller clock.
- CAN-FD timing support.
1,000,000 bit/s (1 Mbps)

he defaults are:
- Interface: socketcan
- Nominal bitrate: 1,000,000 bit/s
- Right arm: can0
- Left arm: can1


sudo ip link set can0 type can bitrate 1000000 && sudo ip link set can0 up
ip -details -statistics link show can0

sudo ip link set can1 type can bitrate 1000000 && sudo ip link set can1 up
ip -details -statistics link show can1

~/miniconda3/envs/motor/bin/python GUI_MultiRobot.py

ip -details -statistics link show can0

command -v candump
# Press check motor status
timeout 10s candump -L can0
timeout 10s candump -L can1


| Motor CAN ID | Joint |
|---:|---|
| 1 | Joint 1 |
| 2 | Joint 2 |
| 3 | Joint 3 |
| 4 | Joint 4 |
| 5 | Joint 5 |
| 6 | Joint 6 |
| 7 | Joint 7 |
| 8 | Gripper |

| Joint | Minimum (rad) | Maximum (rad) | Velocity limit (rad/s) |
|---|---:|---:|---:|
| Joint 1 | -1.25 | 3.00 | 10.47 |
| Joint 2 | -1.70 | 1.70 | 10.47 |
| Joint 3 | -1.57 | 1.57 | 10.47 |
| Joint 4 | 0.00 | 1.80 | 10.47 |
| Joint 5 | -1.50 | 1.50 | 10.47 |
| Joint 6 | -0.75 | 0.75 | 10.47 |
| Joint 7 | -1.40 | 1.40 | 10.47 |

| Joint | Motor type | Send CAN ID | Receive CAN ID | Direction |
|---|---|---:|---:|---:|
| Right/Left Joint 1 | RS04 | 0x01 | 0x01 | -1 |
| Right/Left Joint 2 | RS04 | 0x02 | 0x02 | -1 |
| Right/Left Joint 3 | RS03 | 0x03 | 0x03 | -1 |
| Right/Left Joint 4 | RS03 | 0x04 | 0x04 | -1 |
| Right/Left Joint 5 | RS00 | 0x05 | 0x05 | -1 |
| Right/Left Joint 6 | RS00 | 0x06 | 0x06 | -1 |
| Right/Left Joint 7 | RS00 | 0x07 | 0x07 | -1 |
| Gripper | RS00 | 0x08 | 0x08 | Separate conversion |

ip -details -statistics link show can0 can1


cd ~/openarmx_ws/src/openarmx_motor_manager

env -u PYTHONPATH \
~/miniconda3/envs/motor/bin/python GUI_MultiRobot.py


## Formula
commanded Right Arm Motor 1:
- Target position: 1.0 rad
- Target velocity: 0.1 rad/s
- Feedforward torque: 0 Nm
- \(K_p=10\)
- \(K_d=1\)

And observed:
- Actual position: 0.432 rad
- Actual velocity: 0.017 rad/s
- Torque: 5.788 Nm

![alt text](image.png)
![alt text](image-1.png)


Item	Motor 1 settings
Model	RS04
Torque input range	-120 ~ +120 Nm
Position range	-12.57 ~ +12.57 rad
Velocity range	-15 ~ +15 rad/s
Kp range	0 ~ 5000
Kd range	0 ~ 100
Direction coefficient	-1.0

In particular, the torque feedback increases as the actual position moves farther from the target.
The Motor Manager direction-conversion logic is clearly implemented.

openarmx-arm-driver version 1.3.3.