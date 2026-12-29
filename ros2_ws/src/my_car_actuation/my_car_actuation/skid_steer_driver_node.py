import math
import os
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray


def _write_sysfs(path, value):
    with open(path, 'w', encoding='ascii') as f:
        f.write(str(value))


class SysfsPwm:
    """Linux hardware PWM via /sys/class/pwm/pwmchipX/pwmY."""

    def __init__(self, chip_path, channel, freq_hz):
        if not chip_path or not os.path.isdir(chip_path):
            raise RuntimeError(f"PWM chip path does not exist: '{chip_path}'")

        self.channel = int(channel)
        self.period_ns = int(round(1e9 / max(float(freq_hz), 1.0)))
        self.pwm_dir = os.path.join(chip_path, f'pwm{self.channel}')

        if not os.path.isdir(self.pwm_dir):
            _write_sysfs(os.path.join(chip_path, 'export'), self.channel)
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                period_file = os.path.join(self.pwm_dir, 'period')
                if os.path.exists(period_file) and os.access(period_file, os.W_OK):
                    break
                time.sleep(0.02)

        if not os.path.isdir(self.pwm_dir):
            raise RuntimeError(f"Failed to export PWM channel {self.channel} on {chip_path}")

        self.duty_path = os.path.join(self.pwm_dir, 'duty_cycle')
        self.period_path = os.path.join(self.pwm_dir, 'period')
        self.enable_path = os.path.join(self.pwm_dir, 'enable')

        # Always zero duty_cycle before changing period to avoid EINVAL.
        _write_sysfs(self.duty_path, 0)
        _write_sysfs(self.period_path, self.period_ns)
        try:
            _write_sysfs(os.path.join(self.pwm_dir, 'polarity'), 'normal')
        except OSError:
            pass
        _write_sysfs(self.enable_path, 1)

    def set_duty(self, fraction):
        frac = max(0.0, min(1.0, float(fraction)))
        duty_ns = int(round(frac * self.period_ns))
        _write_sysfs(self.duty_path, duty_ns)

    def disable(self):
        try:
            _write_sysfs(self.duty_path, 0)
            _write_sysfs(self.enable_path, 0)
        except OSError:
            pass


class GpioOutput:
    """Single digital output line via libgpiod v1 (Ubuntu 22.04 python3-libgpiod)."""

    def __init__(self, chip, offset, consumer):
        if offset < 0:
            raise ValueError(f"Invalid GPIO line offset {offset} for {consumer}")
        import gpiod
        if not hasattr(gpiod, 'LINE_REQ_DIR_OUT'):
            raise RuntimeError(
                'Installed python3-libgpiod is not v1.x. '
                'Install Ubuntu 22.04 package: sudo apt install python3-libgpiod'
            )
        self.line = chip.get_line(int(offset))
        self.line.request(
            consumer=consumer,
            type=gpiod.LINE_REQ_DIR_OUT,
            default_vals=[0],
        )

    def set(self, value):
        self.line.set_value(1 if value else 0)

    def close(self):
        try:
            self.line.set_value(0)
            self.line.release()
        except OSError:
            pass


class IBT2Channel:
    """
    IBT-2 (BTS7960) wired in en_pwm mode:
      - R_EN and L_EN tied together -> 1 hardware PWM pin
      - RPWM -> direction GPIO A
      - LPWM -> direction GPIO B
    """

    def __init__(self, pwm, rpwm_gpio, lpwm_gpio):
        self.pwm = pwm
        self.rpwm = rpwm_gpio
        self.lpwm = lpwm_gpio
        self._dir = 0
        self.stop()

    def apply(self, signed_duty):
        if abs(signed_duty) < 1e-4:
            self.stop()
            return

        target_dir = 1 if signed_duty > 0.0 else -1
        if target_dir != self._dir:
            # Cut enable first, add short dead-time, flip direction, then re-apply PWM.
            self.pwm.set_duty(0.0)
            self.rpwm.set(0)
            self.lpwm.set(0)
            time.sleep(0.002)
            if target_dir > 0:
                self.rpwm.set(1)
                self.lpwm.set(0)
            else:
                self.rpwm.set(0)
                self.lpwm.set(1)
            self._dir = target_dir

        self.pwm.set_duty(abs(signed_duty))

    def stop(self):
        self.pwm.set_duty(0.0)
        self.rpwm.set(0)
        self.lpwm.set(0)
        self._dir = 0

    def close(self):
        self.stop()
        self.pwm.disable()
        self.rpwm.close()
        self.lpwm.close()


def _slew(current, target, max_step):
    diff = target - current
    if abs(diff) <= max_step:
        nxt = target
    else:
        nxt = current + math.copysign(max_step, diff)
    # Force one control tick at 0.0 when reversing polarity.
    if current * nxt < 0.0:
        return 0.0
    return nxt


class SkidSteerDriverNode(Node):
    def __init__(self):
        super().__init__('skid_steer_driver')

        self.declare_parameter('dry_run', True)
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('debug_topic', '/wheel_cmd_debug')

        # Skid-steer geometry & limits (measure physical chassis before driving)
        self.declare_parameter('track_width', 0.36)
        self.declare_parameter('skid_slip_factor', 1.2)
        self.declare_parameter('max_wheel_speed_mps', 0.6)
        self.declare_parameter('max_duty', 0.60)
        self.declare_parameter('min_duty', 0.0)
        self.declare_parameter('speed_deadband_mps', 0.01)
        self.declare_parameter('max_duty_rate', 2.0)  # normalized duty/sec ramp
        self.declare_parameter('cmd_timeout_sec', 0.4)
        self.declare_parameter('control_rate_hz', 50.0)
        self.declare_parameter('pwm_freq_hz', 1000.0)

        self.declare_parameter('left_invert', False)
        self.declare_parameter('right_invert', False)

        # Hardware pin mapping (discover via jetson-io.py, /sys/class/pwm/, gpioinfo)
        self.declare_parameter('gpio_chip', '/dev/gpiochip0')
        self.declare_parameter('left_pwm_chip', '')
        self.declare_parameter('left_pwm_channel', 0)
        self.declare_parameter('right_pwm_chip', '')
        self.declare_parameter('right_pwm_channel', 0)
        self.declare_parameter('left_rpwm_line', -1)
        self.declare_parameter('left_lpwm_line', -1)
        self.declare_parameter('right_rpwm_line', -1)
        self.declare_parameter('right_lpwm_line', -1)

        self.dry_run = bool(self.get_parameter('dry_run').value)
        self.track_width = float(self.get_parameter('track_width').value)
        self.skid_slip_factor = float(self.get_parameter('skid_slip_factor').value)
        self.max_wheel_speed = max(float(self.get_parameter('max_wheel_speed_mps').value), 0.05)
        self.max_duty = max(0.0, min(1.0, float(self.get_parameter('max_duty').value)))
        self.min_duty = max(0.0, min(self.max_duty, float(self.get_parameter('min_duty').value)))
        self.deadband = float(self.get_parameter('speed_deadband_mps').value)
        self.max_duty_rate = max(0.1, float(self.get_parameter('max_duty_rate').value))
        self.cmd_timeout = float(self.get_parameter('cmd_timeout_sec').value)
        self.rate_hz = max(10.0, float(self.get_parameter('control_rate_hz').value))
        self.pwm_freq = float(self.get_parameter('pwm_freq_hz').value)
        self.left_invert = bool(self.get_parameter('left_invert').value)
        self.right_invert = bool(self.get_parameter('right_invert').value)

        self._gpio_chip = None
        self._left_drv = None
        self._right_drv = None
        self._hw_closed = False

        if not self.dry_run:
            self._init_hardware()
        else:
            self.get_logger().warn(
                'Running in DRY-RUN mode (no GPIO/PWM output). '
                'Set dry_run:=false after configuring verified pin offsets.'
            )

        self._cmd_v = 0.0
        self._cmd_w = 0.0
        self._last_cmd_t = 0.0
        self._cur_duty_l = 0.0
        self._cur_duty_r = 0.0
        self._last_step_t = time.monotonic()

        self.create_subscription(
            Twist,
            str(self.get_parameter('cmd_vel_topic').value),
            self._cmd_cb,
            10,
        )
        self._debug_pub = self.create_publisher(
            Float64MultiArray,
            str(self.get_parameter('debug_topic').value),
            10,
        )
        self.create_timer(1.0 / self.rate_hz, self._control_step)

        self.get_logger().info(
            f'skid_steer_driver ready (dry_run={self.dry_run}, '
            f'W_eff={self.track_width * self.skid_slip_factor:.3f} m, '
            f'max_duty={self.max_duty:.2f}, pwm_freq={self.pwm_freq:.0f} Hz).'
        )

    def _init_hardware(self):
        import gpiod
        chip_path = str(self.get_parameter('gpio_chip').value)
        self._gpio_chip = gpiod.Chip(chip_path)
        try:
            left_pwm = SysfsPwm(
                str(self.get_parameter('left_pwm_chip').value),
                int(self.get_parameter('left_pwm_channel').value),
                self.pwm_freq,
            )
            right_pwm = SysfsPwm(
                str(self.get_parameter('right_pwm_chip').value),
                int(self.get_parameter('right_pwm_channel').value),
                self.pwm_freq,
            )
            left_rpwm = GpioOutput(
                self._gpio_chip, int(self.get_parameter('left_rpwm_line').value), 'left_rpwm'
            )
            left_lpwm = GpioOutput(
                self._gpio_chip, int(self.get_parameter('left_lpwm_line').value), 'left_lpwm'
            )
            right_rpwm = GpioOutput(
                self._gpio_chip, int(self.get_parameter('right_rpwm_line').value), 'right_rpwm'
            )
            right_lpwm = GpioOutput(
                self._gpio_chip, int(self.get_parameter('right_lpwm_line').value), 'right_lpwm'
            )
            self._left_drv = IBT2Channel(left_pwm, left_rpwm, left_lpwm)
            self._right_drv = IBT2Channel(right_pwm, right_rpwm, right_lpwm)
        except Exception:
            self.close_hardware()
            raise

    def _cmd_cb(self, msg):
        if not (math.isfinite(msg.linear.x) and math.isfinite(msg.angular.z)):
            return
        self._cmd_v = float(msg.linear.x)
        self._cmd_w = float(msg.angular.z)
        self._last_cmd_t = time.monotonic()

    def _speed_to_duty(self, speed_mps):
        if abs(speed_mps) < self.deadband:
            return 0.0
        mag = min(abs(speed_mps) / self.max_wheel_speed, 1.0)
        duty = self.min_duty + (1.0 - self.min_duty) * mag
        duty = min(duty, self.max_duty)
        return math.copysign(duty, speed_mps)

    def _control_step(self):
        now = time.monotonic()
        dt = max(0.001, min(now - self._last_step_t, 0.2))
        self._last_step_t = now

        if (now - self._last_cmd_t) > self.cmd_timeout:
            v_cmd = 0.0
            w_cmd = 0.0
        else:
            v_cmd = self._cmd_v
            w_cmd = self._cmd_w

        w_eff = self.track_width * self.skid_slip_factor
        v_l = v_cmd - 0.5 * w_cmd * w_eff
        v_r = v_cmd + 0.5 * w_cmd * w_eff

        # Desaturate proportionally so turning radius stays intact at max speed.
        peak = max(abs(v_l), abs(v_r))
        if peak > self.max_wheel_speed:
            scale = self.max_wheel_speed / peak
            v_l *= scale
            v_r *= scale

        tgt_l = self._speed_to_duty(v_l)
        tgt_r = self._speed_to_duty(v_r)

        max_step = self.max_duty_rate * dt
        self._cur_duty_l = _slew(self._cur_duty_l, tgt_l, max_step)
        self._cur_duty_r = _slew(self._cur_duty_r, tgt_r, max_step)

        out_l = -self._cur_duty_l if self.left_invert else self._cur_duty_l
        out_r = -self._cur_duty_r if self.right_invert else self._cur_duty_r

        if not self.dry_run and self._left_drv is not None and self._right_drv is not None:
            self._left_drv.apply(out_l)
            self._right_drv.apply(out_r)

        dbg = Float64MultiArray()
        dbg.data = [float(v_l), float(v_r), float(out_l), float(out_r)]
        self._debug_pub.publish(dbg)

    def close_hardware(self):
        if self._hw_closed:
            return
        self._hw_closed = True
        if self._left_drv is not None:
            self._left_drv.close()
        if self._right_drv is not None:
            self._right_drv.close()
        if self._gpio_chip is not None:
            try:
                self._gpio_chip.close()
            except OSError:
                pass


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = SkidSteerDriverNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.close_hardware()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
