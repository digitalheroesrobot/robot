# 왼팔 -> HOME
python3 backhome.py --arm left --duration 5

# 오른팔 -> HOME
python3 backhome.py --arm right --duration 5


그리퍼 앞끝은 openarmx_left_hand 원점에서 Z 방향으로 약 95.42mm 떨어져 있을 가능성이 높습니다. 기존 hand_tcp의 80mm보다 약 15.42mm 앞입니다.


1. 계산 결과
1mm 허용 범위에서 추출한 왼쪽 손가락 앞끝의 평균 좌표는 다음과 같습니다.
항목	hand 좌표계 기준
X	-0.139 mm
Y	+0.508 mm
Z	+95.420 mm

여기서 중요한 사실은 오른쪽 손가락 메시가 Y축 방향으로 반전되어 있다는 것입니다.
- 왼쪽 손가락: Y축 방향으로 한쪽에 배치
- 오른쪽 손가락: Y축 방향으로 반전되어 반대쪽에 배치
- 두 손가락은 X와 Z 방향 형상이 동일
- 닫힘 상태에서는 좌우 대칭으로 중앙을 형성
따라서 두 손가락 앞끝 중앙의 가상 Tool Tip은 다음과 같이 정의할 수 있습니다.
기하학적 기준값
Virtual Spray Tip offset
\[
d=\begin{bmatrix}0\\0\\0.095420\end{bmatrix}\ \mathrm{m}
\]

openarmx_left_hand 원점 기준, hand 좌표계

X 방향의 -0.139mm는 사실상 0에 가까운 값이며, Y 방향은 좌우 대칭을 적용하면 0입니다.
2. 기존 hand_tcp와의 차이
기준	hand 원점에서 Z 거리
기존 hand_tcp	80.000 mm
Virtual Spray Tip	95.420 mm
차이	15.420 mm


ros2 topic echo /joint_states --once

openarmx_left_hand
        |
        | 0.095420 m
        |
        v
Virtual Spray Tip


7. MoveIt Servo를 도입할 때의 실제 개발 순서
저는 우리 프로젝트에서는 다음 순서로 개발하는 것을 권장합니다.
1. 1단계 — 기존 MoveIt 시스템 유지
   
   현재 검증된 CSV → Robot Frame → Grouped Spray Planner → MoveIt → ExecuteTrajectory 구조를 그대로 유지합니다.
   기존 검증 로직 보존
2. 2단계 — MoveIt Servo 설치 및 설정
   
   현재 MoveIt 설정을 기반으로 left_arm 전용 Servo 구성을 추가합니다.
   - move_group_name: left_arm
   - End Effector: openarmx_left_hand
   - Joint feedback: /joint_states
   - 출력: 현재 Controller에 맞는 형식
3. 3단계 — RViz 또는 키보드로 저속 테스트
   
   실제 로봇을 바로 움직이지 않고, 우선 시뮬레이션이나 가짜 하드웨어에서 다음을 검증합니다.
   - X/Y/Z 방향 이동
   - 회전
   - 명령 중지
   - 관절 제한
   - 충돌 감지
4. 4단계 — 실제 OpenArmX V10 연결
   
   Servo와 실제 Controller를 연결합니다. 낮은 속도 제한, 별도의 비상정지, 명령 시간 초과 시 정지 동작을 확인한 후에만 실제 움직임을 시험합니다.
5. 5단계 — RealSense와 MegaPose 연결
   
   카메라에서 물체 Pose를 받아 Robot Frame으로 변환하고, 목표 오차를 Servo 명령으로 변환합니다.
6. 6단계 — CSV 페인팅 경로와 Servo 결합
   
   기존 CSV를 기본 경로로 사용하고, 카메라로 감지한 물체의 움직임이나 표면 위치 변화에 대해서만 Servo 보정을 적용합니다.



ros2 run tf2_ros tf2_echo base_link openarmx_left_hand_tcp

J6/J7을 방향 제어의 우선 관절로 사용하되, 노즐 끝점 위치를 유지하기 위해 J1~J5도 필요하면 같이 움직이게 하는 방식
노즐의 방향을 J6/J7로 조절하면서 TCP가 원하는 위치/작업면에서 벗어나지 않도록 전체 7-DOF가 보정한다.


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

cd ~/openarmx_ws/src/openarmx-painting-robot/scene/scripts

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


  export ROS_DOMAIN_ID=77
export ROS_LOCALHOST_ONLY=1

echo "ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
echo "ROS_LOCALHOST_ONLY=$ROS_LOCALHOST_ONLY"
source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash



cd ~/openarmx_ws
colcon build --packages-select openarmx_bimanual_moveit_config --symlink-install
source install/setup.bash

/openarmx/target_path_markers
/openarmx/actual_path_markers