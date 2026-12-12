# Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International
#
# Copyright (c) 2026 Chengdu Changshu Robot Co., Ltd.
# https://www.openarmx.com
#
# This work is licensed under the Creative Commons Attribution-NonCommercial-ShareAlike
# 4.0 International License (CC BY-NC-SA 4.0).
#
# To view a copy of this license, visit:
# http://creativecommons.org/licenses/by-nc-sa/4.0/
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.


cmake_minimum_required(VERSION 3.8)
project(openarmx_description)

find_package(ament_cmake REQUIRED)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_v10_instance_prefix test/test_v10_instance_prefix.py)
  ament_add_pytest_test(test_three_robot_cell_config test/test_three_robot_cell_config.py)
  ament_add_pytest_test(test_pump_product_world_placement test/test_pump_product_world_placement.py)
  ament_add_pytest_test(test_three_robot_joint_state_aggregator test/test_three_robot_joint_state_aggregator.py)
  ament_add_pytest_test(test_three_robot_moveit_model test/test_three_robot_moveit_model.py)
endif()

install(DIRECTORY launch meshes rviz urdf config srdf
        DESTINATION share/${PROJECT_NAME})

install(PROGRAMS
        scripts/three_robot_cell_visualizer.py
        scripts/three_robot_tcp_trail_visualizer.py
        scripts/three_robot_csv_preview.py
        scripts/three_robot_conveyor_world_model.py
        scripts/pump_product_rviz_visualizer.py
        scripts/three_robot_joint_state_aggregator.py
        DESTINATION lib/${PROJECT_NAME})

ament_package()
