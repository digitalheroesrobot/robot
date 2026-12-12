cmake_minimum_required(VERSION 3.8)
project(openarmx_rviz_renderpanel_host)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rviz_common REQUIRED)
find_package(rviz_rendering REQUIRED)
find_package(rviz_default_plugins REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(Qt5 REQUIRED COMPONENTS Widgets)

add_executable(rviz_renderpanel_host
  src/rviz_renderpanel_host.cpp
)

target_link_libraries(rviz_renderpanel_host
  Qt5::Widgets
)

ament_target_dependencies(rviz_renderpanel_host
  rclcpp
  geometry_msgs
  rviz_common
  rviz_rendering
  rviz_default_plugins
  visualization_msgs
)

install(TARGETS rviz_renderpanel_host
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
