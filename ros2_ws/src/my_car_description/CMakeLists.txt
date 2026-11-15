cmake_minimum_required(VERSION 3.8)
project(my_car_description)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)

# Install launch files, URDF, RViz configurations and Gazebo worlds
install(
  DIRECTORY
    launch
    urdf
    rviz
    worlds
  DESTINATION share/${PROJECT_NAME}
)

# 4. Install Worlds
install(DIRECTORY
  worlds
  DESTINATION share/${PROJECT_NAME}
)

ament_package()