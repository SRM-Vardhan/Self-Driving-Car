import math
import select
import threading
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

# 4x quadrature transition table indexed by (prev_state << 2) | curr_state
# where state = (A << 1) | B
_QUAD_LUT = (
    0,  1, -1,  0,
   -1,  0,  0,  1,
    1,  0,  0, -1,
    0, -1,  1,  0,
)


class QuadratureReader:
    def __init__(self, chip_path, line_a, line_b, consumer, use_pullup=False):
        import gpiod
        if not hasattr(gpiod, 'LINE_REQ_EV_BOTH_EDGES'):
            raise RuntimeError(
                'Installed python3-libgpiod is not v1.x. '
                'Install Ubuntu 22.04 package: sudo apt install python3-libgpiod'
            )

        self._gpiod = gpiod
        self._chip = gpiod.Chip(chip_path)
        flags = getattr(gpiod, 'LINE_REQ_FLAG_BIAS_PULL_UP', 0) if use_pullup else 0

        self._line_a = self._chip.get_line(int(line_a))
        self._line_b = self._chip.get_line(int(line_b))
        self._line_a.request(consumer=f'{consumer}_a', type=gpiod.LINE_REQ_EV_BOTH_EDGES, flags=flags)
        self._line_b.request(consumer=f'{consumer}_b', type=gpiod.LINE_REQ_EV_BOTH_EDGES, flags=flags)

        self._a = self._line_a.get_value()
        self._b = self._line_b.get_value()
        self._prev = (self._a << 1) | self._b

        self._lock = threading.Lock()
        self._ticks = 0
        self._missed = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        fd_a = self._line_a.event_get_fd()
        fd_b = self._line_b.event_get_fd()
        rising = self._gpiod.LineEvent.RISING_EDGE

        while not self._stop.is_set():
            readable, _, _ = select.select([fd_a, fd_b], [], [], 0.05)
            if not readable:
                continue

            events = []
            if fd_a in readable:
                for ev in self._line_a.event_read_multiple():
                    events.append((ev.sec, ev.nsec, 0, 1 if ev.type == rising else 0))
            if fd_b in readable:
                for ev in self._line_b.event_read_multiple():
                    events.append((ev.sec, ev.nsec, 1, 1 if ev.type == rising else 0))

            events.sort(key=lambda item: (item[0], item[1]))
            delta_sum = 0
            missed_sum = 0
            for _, _, ch, val in events:
                if ch == 0:
                    self._a = val
                else:
                    self._b = val
                curr = (self._a << 1) | self._b
                d = _QUAD_LUT[(self._prev << 2) | curr]
                if d == 0 and curr != self._prev:
                    missed_sum += 1
                self._prev = curr
                delta_sum += d

            with self._lock:
                self._ticks += delta_sum
                self._missed += missed_sum

    def read(self):
        with self._lock:
            return self._ticks, self._missed

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1.0)
        for line in (self._line_a, self._line_b):
            try:
                line.release()
            except OSError:
                pass
        try:
            self._chip.close()
        except OSError:
            pass


class WheelEncoderNode(Node):
    def __init__(self):
        super().__init__('wheel_encoder')

        self.declare_parameter('dry_run', True)
        self.declare_parameter('gpio_chip', '/dev/gpiochip0')
        self.declare_parameter('left_a_line', -1)
        self.declare_parameter('left_b_line', -1)
        self.declare_parameter('right_a_line', -1)
        self.declare_parameter('right_b_line', -1)
        self.declare_parameter('use_pullup', False)

        # Effective quadrature counts per FULL WHEEL revolution (PPR * gear_ratio * 4)
        self.declare_parameter('ticks_per_rev', 400.0)
        self.declare_parameter('left_wheel_joint', 'left_rear_wheel_joint')
        self.declare_parameter('right_wheel_joint', 'right_rear_wheel_joint')
        self.declare_parameter('left_invert', False)
        self.declare_parameter('right_invert', False)
        self.declare_parameter('publish_rate_hz', 50.0)
        self.declare_parameter('joint_states_topic', '/joint_states')

        self.dry_run = bool(self.get_parameter('dry_run').value)
        self.rad_per_tick = (2.0 * math.pi) / max(float(self.get_parameter('ticks_per_rev').value), 1.0)
        self.left_joint = str(self.get_parameter('left_wheel_joint').value)
        self.right_joint = str(self.get_parameter('right_wheel_joint').value)
        self.left_sign = -1.0 if bool(self.get_parameter('left_invert').value) else 1.0
        self.right_sign = -1.0 if bool(self.get_parameter('right_invert').value) else 1.0
        rate_hz = max(10.0, float(self.get_parameter('publish_rate_hz').value))

        self._left_enc = None
        self._right_enc = None
        if not self.dry_run:
            chip = str(self.get_parameter('gpio_chip').value)
            use_pullup = bool(self.get_parameter('use_pullup').value)
            self._left_enc = QuadratureReader(
                chip,
                int(self.get_parameter('left_a_line').value),
                int(self.get_parameter('left_b_line').value),
                'left_enc',
                use_pullup=use_pullup,
            )
            self._right_enc = QuadratureReader(
                chip,
                int(self.get_parameter('right_a_line').value),
                int(self.get_parameter('right_b_line').value),
                'right_enc',
                use_pullup=use_pullup,
            )
        else:
            self.get_logger().warn(
                'Running in DRY-RUN mode (publishing zero wheel ticks). '
                'Set dry_run:=false after configuring verified encoder GPIO lines.'
            )

        self._last_pos_l = 0.0
        self._last_pos_r = 0.0
        self._last_missed = 0
        self._last_t = time.monotonic()

        self._pub = self.create_publisher(
            JointState,
            str(self.get_parameter('joint_states_topic').value),
            10,
        )
        self.create_timer(1.0 / rate_hz, self._publish)
        self.get_logger().info(
            f'wheel_encoder ready (dry_run={self.dry_run}, '
            f'joints=[{self.left_joint}, {self.right_joint}]).'
        )

    def _publish(self):
        now = time.monotonic()
        dt = max(now - self._last_t, 1e-4)
        self._last_t = now

        if self.dry_run or self._left_enc is None or self._right_enc is None:
            ticks_l, missed_l = 0, 0
            ticks_r, missed_r = 0, 0
        else:
            ticks_l, missed_l = self._left_enc.read()
            ticks_r, missed_r = self._right_enc.read()

        pos_l = ticks_l * self.rad_per_tick * self.left_sign
        pos_r = ticks_r * self.rad_per_tick * self.right_sign
        vel_l = (pos_l - self._last_pos_l) / dt
        vel_r = (pos_r - self._last_pos_r) / dt
        self._last_pos_l = pos_l
        self._last_pos_r = pos_r

        total_missed = missed_l + missed_r
        if total_missed > self._last_missed:
            self.get_logger().warn(
                f'Missed/invalid quadrature jumps detected (total={total_missed}). '
                'Check signal noise or encoder pulse rate vs Linux latency.',
                throttle_duration_sec=2.0,
            )
            self._last_missed = total_missed

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = [self.left_joint, self.right_joint]
        msg.position = [pos_l, pos_r]
        msg.velocity = [vel_l, vel_r]
        self._pub.publish(msg)

    def close_hardware(self):
        if self._left_enc is not None:
            self._left_enc.close()
        if self._right_enc is not None:
            self._right_enc.close()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = WheelEncoderNode()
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
