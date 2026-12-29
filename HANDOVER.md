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
- `ekf_node.rear_axle_to_base_x`: 0.0 m (distance from rear-axle midpoint forward to `base_link`)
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

## 7. Direct Jetson Actuation (`my_car_actuation`, Skid-Steer, Dual IBT-2)

No MCU (Pi/Arduino/STM32) is used. Both nodes default to `dry_run: true` in `config/jetson.yaml` until real pin numbers are verified.

Launch commands (one terminal per node):

    ros2 run my_car_actuation skid_steer_driver --ros-args --params-file ~/Desktop/Self-Driving-Car/config/jetson.yaml
    ros2 run my_car_actuation wheel_encoder --ros-args --params-file ~/Desktop/Self-Driving-Car/config/jetson.yaml

### J12 40-Pin Wiring Summary (3.3 V Logic ONLY — Not 5 V Tolerant)
- **Livox Mid-360 LiDAR:** RJ45 Ethernet (static IP matching subnet) + 12 V (Buck 2).
- **Camera:** USB 3.2 Type-A (or MIPI CSI slot).
- **Jetson Power (`J16`):** 19 V regulated (Buck 1).
- **MPU6500 IMU (I2C, 3.3 V):** VCC=Pin 1, SDA=Pin 3, SCL=Pin 5, GND=Pin 6 (AD0->GND for `0x68`). Publish **either** MPU6500 **or** Livox internal IMU to `/imu`, never both.
- **u-blox NEO-6M GPS (UART1):** VCC=Pin 4 (5 V only if onboard 3.3 V reg), RX<-Pin 8 (TXD), TX->Pin 10 (RXD, verify <=3.3 V), GND=Pin 9.
- **Left Encoder (<=3.3 V A/B):** A=Pin 16, B=Pin 18, GND=Pin 20. (Use resistor divider if 5 V.)
- **Right Encoder (<=3.3 V A/B):** A=Pin 22, B=Pin 13, GND=Pin 14. (Use resistor divider if 5 V.)
- **Left IBT-2 (`en_pwm`, via 3.3 V->5 V level shifter):** RPWM=Pin 29, LPWM=Pin 31, R_EN+L_EN tied=Pin 32 (HW PWM, 1 kHz), GND=Pin 30, logic VCC=5 V (Buck 3).
- **Right IBT-2 (`en_pwm`, via 3.3 V->5 V level shifter):** R_EN+L_EN tied=Pin 33 (HW PWM, 1 kHz), RPWM=Pin 35, LPWM=Pin 37, GND=Pin 34, logic VCC=5 V (Buck 3).
- **Common Star GND:** Tie battery negative (post-fuse/E-stop), all buck OUT-, Jetson GND (Pins 25/39), shifter GND, IBT-2 logic GND, and encoder GND together.
- **Level shifter:** `2x 74AHCT125` or `1x 74HCT244` (VCC=5 V Buck 3, `/OE`->GND). Do not use passive I2C shifters for PWM.

### Before Flipping `dry_run: false`
1. Enable HW PWM on Pins 32 & 33 in `sudo /opt/nvidia/jetson-io/jetson-io.py` (leave `SPI1` and `I2S0` disabled), then reboot.
2. Run `ls -l /sys/class/pwm/` and `gpioinfo gpiochip0`, then fill `left_pwm_chip`/`right_pwm_chip`, `*_line` offsets, `track_width`, `ticks_per_rev`, and `max_wheel_speed_mps` in `config/jetson.yaml`.
3. Keep `ekf_node.rear_axle_to_base_x: 0.0` (skid-steer pivot is chassis center, not rear axle) and keep `pwm_freq_hz: 1000.0` for BTS7960 `R_EN`/`L_EN` PWM mode.
4. Keep drive wheels elevated off the ground while testing direction (`left_invert`/`right_invert`) and confirming 1 full forward wheel rotation logs `+6.28 rad` with zero missed quadrature jumps.
5. Watch `jtop` and LiFePO4 fuse/E-stop during first floor tests.
