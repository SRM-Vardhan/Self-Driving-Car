# Self-Driving-Car — Jetson Orin Nano Software Handover

## 1. Board & Access
- Hardware: Jetson Orin Nano 8GB Developer Kit (128GB microSD card)
- OS / SDK: JetPack 6.2.3 (Jetson Linux R36, Ubuntu 22.04)
- ROS 2: Humble (ros-humble-ros-base), ROS_DOMAIN_ID=20, ROS_LOCALHOST_ONLY=0
- User: vardhan (password shared separately)
- USB-C SSH: ssh vardhan@192.168.55.1 (or current Wi-Fi IP via hostname -I)
- Workspace: /home/vardhan/Desktop/Self-Driving-Car/ros2_ws
- Installed packages: my_car_interfaces, my_car_lane_detection, my_car_localization, my_car_planning, my_car_slam, my_car_waypoints, my_car_yolo (only ekf_node, global_planner, and local_planner were smoke-tested)
- Excluded on ARM64: my_car_description (ignored via local COLCON_IGNORE; Gazebo stays on laptop)
- Shutdown rule: ALWAYS run `sudo poweroff` and wait 10-15s until the green LED turns off before unplugging the 19V supply (protects the microSD card).

## 2. Launch Commands (one terminal per node)

    ros2 run my_car_localization ekf_node --ros-args --params-file ~/Desktop/Self-Driving-Car/config/jetson.yaml
    ros2 run my_car_planning global_planner --ros-args --params-file ~/Desktop/Self-Driving-Car/config/jetson.yaml
    ros2 run my_car_planning local_planner --ros-args --params-file ~/Desktop/Self-Driving-Car/config/jetson.yaml

Optional monitoring:
- Run `jtop` in a separate SSH terminal to check CPU, RAM, fan, and temperature.
- For live RViz2 from a laptop on the same network, set `ROS_DOMAIN_ID=20` and `ROS_LOCALHOST_ONLY=0` on the laptop (leave Gazebo terminals isolated with `ROS_LOCALHOST_ONLY=1`).

## 3. Required Sensor & Transform Interfaces (for Electronics / Integration)

| Interface | Type | QoS / Notes |
| :--- | :--- | :--- |
| `/imu` | `sensor_msgs/msg/Imu` | Sensor data (`BEST_EFFORT`, `VOLATILE`). REP-103: CCW turn viewed from above = positive `angular_velocity.z`. |
| `/joint_states` | `sensor_msgs/msg/JointState` | Subscribed `BEST_EFFORT` (accepts both `RELIABLE` and `BEST_EFFORT`). Forward wheel motion must increase joint positions positively. |
| `/scan` | `sensor_msgs/msg/PointCloud2` | Obstacle input for `local_planner_node`. |
| `/gps/fix` | `sensor_msgs/msg/NavSatFix` | Optional; `use_gps_position` defaults to `false` for indoor tests. Enable outdoors only after verifying fix & covariance. |
| `/target_waypoint` | `geometry_msgs/msg/Point` | Goal input consumed by `global_planner`. |
| `map -> odom` TF | Transform | Must be provided externally (static transform for bench tests, or LiDAR localization). `ekf_node` publishes `odom -> base_link`. |
| Outputs | `/ekf/odom`, `/global_path`, `/cmd_vel` | Verified to 3.9 mm 2D error and 0.01 deg yaw error in straight+turn Gazebo baseline before handover. |

## 4. Physical Parameters to Confirm in config/jetson.yaml

Current defaults come from the simulation URDF. Measure the physical chassis and update before driving on the floor:
- `ekf_node.wheel_radius`: 0.06 m (loaded rear tire radius)
- `ekf_node.rear_axle_to_base_x`: 0.25 m (distance from rear-axle midpoint forward to `base_link`)
- `ekf_node.left_wheel_joint` / `right_wheel_joint`: `left_rear_wheel_joint` / `right_rear_wheel_joint` (must match `/joint_states` names)
- `ekf_node.gps_lever_arm`: `[-0.12, 0.0, 0.114]` (needed only when `use_gps_position: true` outdoors)
- `local_planner_node.vehicle.wheelbase`: 0.50 m
- `local_planner_node.vehicle.half_width`: 0.22 m
- `local_planner_node.vehicle.max_velocity`: 0.3 m/s (conservative starting cap)
- `global_planner.inflation_radius`: 0.30 m (keep at least `half_width + safety.min_clearance`)

## 5. First-Test Safety Notes
- Power the Jetson from a regulated supply rated for its load — never raw, unfiltered motor/battery voltage.
- Elevate all drive wheels off the ground before starting `local_planner` or any motor controller.
- Keep a physical emergency-stop or quick battery disconnect within reach during floor tests.
- Keep `use_gps_position: false` indoors.

## 6. Updating Code Later
Built with `--symlink-install`, so Python (`.py`) edits pulled via `git pull` take effect on the next node restart without rebuilding. Only re-run `colcon build --symlink-install` if new files, `setup.py`, or `package.xml` change. Do not remove `ros2_ws/src/my_car_description/COLCON_IGNORE` on the Jetson.
