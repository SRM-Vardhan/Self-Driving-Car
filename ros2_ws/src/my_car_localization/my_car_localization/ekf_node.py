import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import Imu, JointState, NavSatFix
from tf2_ros import TransformBroadcaster

from my_car_localization.eskf_math import CHI2_99, FullErrorStateEKF, GeodeticToENU


class EKFNode(Node):
    def __init__(self):
        super().__init__('ekf_node')

        # --- Hardware / topic parameters (override via YAML or --ros-args on Jetson) ---
        self.declare_parameter('wheel_radius', 0.06)
        self.declare_parameter('left_wheel_joint', 'left_rear_wheel_joint')
        self.declare_parameter('right_wheel_joint', 'right_rear_wheel_joint')
        self.declare_parameter('imu_topic', '/imu')
        self.declare_parameter('gps_topic', '/gps/fix')
        self.declare_parameter('joint_states_topic', '/joint_states')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('odom_topic', '/ekf/odom')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('publish_tf', True)
        self.declare_parameter('planar_mode', True)

        # GPS stays OFF by default for indoor bench tests; enable outdoors after checking fix quality
        self.declare_parameter('use_gps_position', False)
        self.declare_parameter('gps_gain', 0.01)
        self.declare_parameter('gps_max_variance_m2', 9.0)  # 3 m 1-sigma max
        self.declare_parameter('allow_unknown_gps_cov', False)
        self.declare_parameter('gps_max_jump_m', 5.0)
        self.declare_parameter('gps_lever_arm', [-0.12, 0.0, 0.114])

        # Wheel spike / slip guards and stationary hold
        self.declare_parameter('max_wheel_step_m', 0.50)
        self.declare_parameter('max_wheel_diff_m', 0.30)
        self.declare_parameter('max_wheel_speed_mps', 5.0)
        self.declare_parameter('zupt_hold_sec', 0.30)
        self.declare_parameter('imu_cal_samples', 25)
        self.declare_parameter('init_gyro_bias_std', 0.001)
        self.declare_parameter('wheel_vx_sigma', 0.05)
        self.declare_parameter('wheel_vy_sigma', 0.15)
        self.declare_parameter('wheel_vz_sigma', 0.15)
        self.declare_parameter('rear_axle_to_base_x', 0.25)

        self.wheel_radius = float(self.get_parameter('wheel_radius').value)
        self.left_wheel_joint = str(self.get_parameter('left_wheel_joint').value)
        self.right_wheel_joint = str(self.get_parameter('right_wheel_joint').value)
        self.odom_frame = str(self.get_parameter('odom_frame').value)
        self.base_frame = str(self.get_parameter('base_frame').value)
        self.publish_tf = bool(self.get_parameter('publish_tf').value)
        self.planar_mode = bool(self.get_parameter('planar_mode').value)

        self.use_gps_position = bool(self.get_parameter('use_gps_position').value)
        self.gps_gain = float(self.get_parameter('gps_gain').value)
        self.gps_max_variance_m2 = float(self.get_parameter('gps_max_variance_m2').value)
        self.allow_unknown_gps_cov = bool(self.get_parameter('allow_unknown_gps_cov').value)
        self.gps_max_jump_m = float(self.get_parameter('gps_max_jump_m').value)
        self.gps_lever_arm = np.asarray(self.get_parameter('gps_lever_arm').value, dtype=float)
        if self.gps_lever_arm.shape != (3,):
            raise ValueError('gps_lever_arm must have exactly 3 elements [x, y, z].')

        self.max_wheel_step_m = float(self.get_parameter('max_wheel_step_m').value)
        self.max_wheel_diff_m = float(self.get_parameter('max_wheel_diff_m').value)
        self.max_wheel_speed_mps = float(self.get_parameter('max_wheel_speed_mps').value)
        self.zupt_hold_sec = float(self.get_parameter('zupt_hold_sec').value)
        self.imu_cal_samples = int(self.get_parameter('imu_cal_samples').value)
        self.init_gyro_bias_std = float(self.get_parameter('init_gyro_bias_std').value)
        self.wheel_vx_sigma = float(self.get_parameter('wheel_vx_sigma').value)
        self.wheel_vy_sigma = float(self.get_parameter('wheel_vy_sigma').value)
        self.wheel_vz_sigma = float(self.get_parameter('wheel_vz_sigma').value)
        self.rear_axle_to_base_x = float(self.get_parameter('rear_axle_to_base_x').value)

        self.ekf = FullErrorStateEKF()
        self._reset_filter_state()

        # BEST_EFFORT connects to both RELIABLE (Gazebo) and BEST_EFFORT (hardware) publishers
        joint_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            depth=10,
        )

        self.imu_sub = self.create_subscription(
            Imu, str(self.get_parameter('imu_topic').value),
            self.imu_callback, qos_profile_sensor_data
        )
        self.joint_sub = self.create_subscription(
            JointState, str(self.get_parameter('joint_states_topic').value),
            self.joint_callback, joint_qos
        )
        self.cmd_sub = self.create_subscription(
            Twist, str(self.get_parameter('cmd_vel_topic').value),
            self.cmd_callback, 10
        )
        self.gps_sub = None
        if self.use_gps_position:
            self.gps_sub = self.create_subscription(
                NavSatFix, str(self.get_parameter('gps_topic').value),
                self.gps_callback, qos_profile_sensor_data
            )

        self.odom_pub = self.create_publisher(
            Odometry, str(self.get_parameter('odom_topic').value), 10
        )
        self.tf_broadcaster = TransformBroadcaster(self)

        self.get_logger().info(
            f"EKF ready (wheel_radius={self.wheel_radius:.4f} m, "
            f"rear_axle_to_base_x={self.rear_axle_to_base_x:.3f} m, "
            f"use_gps_position={self.use_gps_position}, planar_mode={self.planar_mode}, "
            f"publish_tf={self.publish_tf})."
        )

    def _reset_filter_state(self):
        self.ekf.p = np.zeros(3)
        self.ekf.v = np.zeros(3)
        self.ekf.q = np.array([1.0, 0.0, 0.0, 0.0])
        self.ekf.ba = np.zeros(3)
        self.ekf.bg = np.zeros(3)
        self.ekf.gps_lever_arm = np.zeros(3)  # Lever arm handled explicitly on GPS anchor updates
        self.ekf.sigma_a = 0.05
        self.ekf.R_wheel = np.diag([
            self.wheel_vx_sigma,
            self.wheel_vy_sigma,
            self.wheel_vz_sigma,
        ]) ** 2
        bg_var = self.init_gyro_bias_std ** 2
        self.ekf.P = np.diag([
            0.05, 0.05, 0.05,
            0.05, 0.05, 0.05,
            1e-4, 1e-4, 1e-5,
            0.005, 0.005, 0.005,
            bg_var, bg_var, bg_var,
        ])

        self.geo2enu = None
        self._gps_init_lever_enu = np.zeros(2)
        self.last_imu_time = None
        self.last_joint_time = None
        self.last_wheel_pos = None
        self.rear_axle_p = np.zeros(3)
        self.cmd_active = False
        self.stationary_since = None
        self.is_stationary = False
        self._init_accels = []
        self._init_gyros = []
        self._imu_calibrated = False
        self._last_w_body = np.zeros(3)

    def _forward_xy(self):
        Rm = self.ekf.get_state()['rotmat']
        fwd = np.array([Rm[0, 0], Rm[1, 0], 0.0])
        n = np.linalg.norm(fwd[:2])
        if n > 1e-6:
            fwd[:2] /= n
        else:
            fwd[:] = [1.0, 0.0, 0.0]
        return fwd

    def _base_from_rear(self):
        return self.rear_axle_p + self._forward_xy() * self.rear_axle_to_base_x

    def cmd_callback(self, msg):
        if abs(msg.linear.x) > 0.01 or abs(msg.angular.z) > 0.01:
            self.cmd_active = True
            self.is_stationary = False
            self.stationary_since = None
        else:
            self.cmd_active = False

    def imu_callback(self, msg):
        current_time = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

        if self.last_imu_time is not None and current_time < self.last_imu_time - 0.5:
            self.get_logger().warn('Clock jumped backwards (sim reset). Resetting EKF state.')
            self._reset_filter_state()
            self.last_imu_time = current_time
            return

        accel = np.array([
            msg.linear_acceleration.x,
            msg.linear_acceleration.y,
            msg.linear_acceleration.z,
        ], dtype=float)
        gyro = np.array([
            msg.angular_velocity.x,
            msg.angular_velocity.y,
            msg.angular_velocity.z,
        ], dtype=float)
        if not (np.all(np.isfinite(accel)) and np.all(np.isfinite(gyro))):
            return

        if not self._imu_calibrated:
            self._init_accels.append(accel)
            self._init_gyros.append(gyro)
            self.last_imu_time = current_time
            if len(self._init_accels) >= self.imu_cal_samples:
                mean_accel = np.mean(self._init_accels, axis=0)
                mean_gyro = np.mean(self._init_gyros, axis=0)
                self.ekf.align_roll_pitch_from_accel(mean_accel)
                Rm = self.ekf.get_state()['rotmat']
                if abs(np.linalg.norm(mean_accel) - 9.81) < 0.5:
                    self.ekf.ba = Rm.T @ (Rm @ mean_accel + self.ekf.g)
                if np.linalg.norm(mean_gyro) < 0.1:
                    self.ekf.bg = mean_gyro
                self.rear_axle_p = self.ekf.p - self._forward_xy() * self.rear_axle_to_base_x
                self.rear_axle_p[2] = 0.0
                self._imu_calibrated = True
                self.get_logger().info('IMU attitude, accel bias, and gyro bias calibrated.')
            return

        dt = current_time - self.last_imu_time
        if dt <= 0.0:
            return
        self.last_imu_time = current_time
        if dt > 0.5:
            return

        if self.is_stationary:
            self.ekf.v[:] = 0.0
            self._last_w_body[:] = 0.0
            self.ekf.p[:2] = self._base_from_rear()[:2]
            if self.planar_mode:
                self.ekf.p[2] = 0.0
            self.publish_state(msg.header.stamp)
            return

        self._last_w_body = gyro - self.ekf.bg
        self.ekf.predict(accel, gyro, dt)
        self.ekf.p[:2] = self._base_from_rear()[:2]
        if self.planar_mode:
            self.ekf.p[2] = 0.0
            self.ekf.v[2] = 0.0
        self.publish_state(msg.header.stamp)

    def joint_callback(self, msg):
        if not msg.name or not msg.position:
            return
        try:
            idx_l = msg.name.index(self.left_wheel_joint)
            idx_r = msg.name.index(self.right_wheel_joint)
            pos_l = float(msg.position[idx_l])
            pos_r = float(msg.position[idx_r])
        except (ValueError, IndexError):
            return
        if not (np.isfinite(pos_l) and np.isfinite(pos_r)):
            return

        current_time = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if (
            self.last_joint_time is None
            or not self._imu_calibrated
            or current_time < self.last_joint_time - 0.5
        ):
            self.last_joint_time = current_time
            self.last_wheel_pos = (pos_l, pos_r)
            return

        dt = current_time - self.last_joint_time
        if dt < 0.005:
            return

        ds_l = (pos_l - self.last_wheel_pos[0]) * self.wheel_radius
        ds_r = (pos_r - self.last_wheel_pos[1]) * self.wheel_radius
        self.last_joint_time = current_time
        self.last_wheel_pos = (pos_l, pos_r)

        if abs(ds_l) > self.max_wheel_step_m or abs(ds_r) > self.max_wheel_step_m:
            self.get_logger().warn(
                f'Rejected wheel step jump (ds_l={ds_l:.3f}, ds_r={ds_r:.3f} m).',
                throttle_duration_sec=2.0,
            )
            return

        if abs(ds_l - ds_r) > self.max_wheel_diff_m:
            self.get_logger().warn(
                f'Rejected wheel diff spike (ds_l={ds_l:.3f}, ds_r={ds_r:.3f} m).',
                throttle_duration_sec=2.0,
            )
            return

        if abs(ds_l) < 1e-5 and abs(ds_r) < 1e-5:
            if self.cmd_active:
                return
            if self.is_stationary:
                self.ekf.v[:] = 0.0
                return
            if self.stationary_since is None:
                self.stationary_since = current_time
            elif (current_time - self.stationary_since) >= self.zupt_hold_sec:
                self.is_stationary = True
                self.ekf.v[:] = 0.0
                self.ekf.P[3:6, :] = 0.0
                self.ekf.P[:, 3:6] = 0.0
                self.ekf.P[3:6, 3:6] = np.eye(3) * 0.01
                return
            self.ekf.update_wheel_velocity(0.0, 0.0, gate=CHI2_99[3])
            return

        v_left = ds_l / dt
        v_right = ds_r / dt
        if abs(v_left) > self.max_wheel_speed_mps or abs(v_right) > self.max_wheel_speed_mps:
            self.get_logger().warn(
                f'Rejected implausible wheel speed (v_l={v_left:.2f}, v_r={v_right:.2f} m/s).',
                throttle_duration_sec=2.0,
            )
            return

        self.stationary_since = None
        self.is_stationary = False

        ds = 0.5 * (ds_l + ds_r)
        self.rear_axle_p += self._forward_xy() * ds
        self.ekf.p[:2] = self._base_from_rear()[:2]

        v_lat = float(self._last_w_body[2]) * self.rear_axle_to_base_x
        self.ekf.update_wheel_velocity(v_left, v_right, gate=CHI2_99[3], v_lat=v_lat)

    def gps_callback(self, msg):
        if not self.use_gps_position or not self._imu_calibrated:
            return
        if msg.status.status < 0:
            return
        if not (
            np.isfinite(msg.latitude)
            and np.isfinite(msg.longitude)
            and np.isfinite(msg.altitude)
        ):
            return

        if msg.position_covariance_type == NavSatFix.COVARIANCE_TYPE_UNKNOWN:
            if not self.allow_unknown_gps_cov:
                return
        else:
            var_e = float(msg.position_covariance[0])
            var_n = float(msg.position_covariance[4])
            if (
                not (np.isfinite(var_e) and np.isfinite(var_n))
                or var_e < 0.0
                or var_n < 0.0
                or max(var_e, var_n) > self.gps_max_variance_m2
            ):
                return

        Rm = self.ekf.get_state()['rotmat']
        if self.geo2enu is None:
            self.geo2enu = GeodeticToENU(msg.latitude, msg.longitude, msg.altitude)
            self._gps_init_lever_enu = (Rm @ self.gps_lever_arm)[:2].copy()
            self.get_logger().info('GPS origin locked (lever-arm compensated).')
            return

        if self.is_stationary:
            return

        enu_pos = self.geo2enu(msg.latitude, msg.longitude, msg.altitude)
        lever_shift = (Rm @ self.gps_lever_arm)[:2] - self._gps_init_lever_enu
        body_gps_xy = enu_pos[:2] - lever_shift
        err = body_gps_xy - self._base_from_rear()[:2]
        if np.linalg.norm(err) > self.gps_max_jump_m:
            self.get_logger().warn(
                f'Rejected GPS jump ({np.linalg.norm(err):.2f} m from wheel anchor).',
                throttle_duration_sec=2.0,
            )
            return

        self.rear_axle_p[:2] += self.gps_gain * err

    def publish_state(self, stamp):
        state = self.ekf.get_state()
        p = state['position']
        q = state['quaternion']
        P = state['covariance']
        v_body = state['rotmat'].T @ state['velocity']

        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = self.odom_frame
        t.child_frame_id = self.base_frame
        t.transform.translation.x = float(p[0])
        t.transform.translation.y = float(p[1])
        t.transform.translation.z = float(p[2])
        t.transform.rotation.x = float(q[1])
        t.transform.rotation.y = float(q[2])
        t.transform.rotation.z = float(q[3])
        t.transform.rotation.w = float(q[0])
        if self.publish_tf:
            self.tf_broadcaster.sendTransform(t)

        odom_msg = Odometry()
        odom_msg.header = t.header
        odom_msg.child_frame_id = t.child_frame_id
        odom_msg.pose.pose.position.x = float(p[0])
        odom_msg.pose.pose.position.y = float(p[1])
        odom_msg.pose.pose.position.z = float(p[2])
        odom_msg.pose.pose.orientation = t.transform.rotation
        odom_msg.twist.twist.linear.x = float(v_body[0])
        odom_msg.twist.twist.linear.y = float(v_body[1])
        odom_msg.twist.twist.linear.z = float(v_body[2])
        odom_msg.twist.twist.angular.x = float(self._last_w_body[0])
        odom_msg.twist.twist.angular.y = float(self._last_w_body[1])
        odom_msg.twist.twist.angular.z = float(self._last_w_body[2])

        pose_cov = np.zeros(36, dtype=float)
        for p_i, c_i in ((0, 0), (1, 7), (2, 14), (6, 21), (7, 28), (8, 35)):
            pose_cov[c_i] = float(P[p_i, p_i])
        odom_msg.pose.covariance = pose_cov.tolist()

        twist_cov = np.zeros(36, dtype=float)
        twist_cov[0] = float(P[3, 3])
        twist_cov[7] = float(P[4, 4])
        twist_cov[14] = float(P[5, 5])
        w_var = float(self.ekf.sigma_w ** 2)
        twist_cov[21] = w_var
        twist_cov[28] = w_var
        twist_cov[35] = w_var
        odom_msg.twist.covariance = twist_cov.tolist()

        self.odom_pub.publish(odom_msg)


def main(args=None):
    rclpy.init(args=args)
    node = EKFNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
