#!/usr/bin/env python3
"""Simple, map-frame 8-connected A* global planner for ROS 2 Humble.

Interfaces (kept compatible with this project's waypoint/local-planner nodes):
  Subscribes:
    /map                         nav_msgs/msg/OccupancyGrid
    /target_waypoint             geometry_msgs/msg/Point (x/y in map frame)
    /odom                        nav_msgs/msg/Odometry (configurable)
  Publishes:
    /global_path                 nav_msgs/msg/Path (frame_id = map)

This node only plans and publishes a path. It deliberately does NOT publish
/cmd_vel; the downstream Local Planner/controller owns vehicle motion.

Gazebo Classic coordinate calibration used by this project's current launch file:
  vehicle spawn in world: (-2.0, -0.5, yaw 0)
  initial Gazebo Classic /odom (world source): (-2.0, -0.5, yaw 0)
Therefore map_T_odom is initially configured as x=0.0, y=0.0, yaw=0.
These are ROS parameters and must be changed if the spawn pose or localization
origin changes. The map and Gazebo world must share the same axes for this
initial offset to be valid.
"""

from __future__ import annotations

import heapq
import itertools
import math
import time
from typing import Iterable, List, Optional, Sequence, Tuple

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)

from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path


Cell = Tuple[int, int]
WorldPoint = Tuple[float, float]


def quaternion_to_yaw(q) -> float:
    """Return planar yaw from a ROS quaternion."""
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


def octile_heuristic(a: Cell, b: Cell) -> float:
    """Admissible heuristic for an 8-connected grid (1 / sqrt(2) costs)."""
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    diagonal = min(dx, dy)
    straight = max(dx, dy) - diagonal
    return straight + math.sqrt(2.0) * diagonal


def inflate_occupancy(
    width: int,
    height: int,
    data: Sequence[int],
    resolution: float,
    inflation_radius: float,
    occupied_threshold: int = 50,
    allow_unknown: bool = False,
) -> bytearray:
    """Build a flat blocked-cell grid from OccupancyGrid data.

    Occupied cells (>= threshold) are inflated by a circular radius.
    Unknown cells are blocked by default, but are not themselves expanded.
    ROS OccupancyGrid data is row-major with index = y * width + x.
    """
    if width <= 0 or height <= 0:
        raise ValueError("Occupancy grid width and height must be positive")
    if resolution <= 0.0 or not math.isfinite(resolution):
        raise ValueError("Occupancy grid resolution must be finite and positive")
    if len(data) != width * height:
        raise ValueError(
            f"Occupancy data length {len(data)} does not match {width}x{height}"
        )
    if inflation_radius < 0.0 or not math.isfinite(inflation_radius):
        raise ValueError("inflation_radius must be finite and non-negative")

    total = width * height
    blocked = bytearray(total)
    occupied_indices: List[Cell] = []

    for index, value in enumerate(data):
        if value < 0:
            if not allow_unknown:
                blocked[index] = 1
        elif value >= occupied_threshold:
            x = index % width
            y = index // width
            occupied_indices.append((x, y))
            blocked[index] = 1

    radius_cells = int(math.ceil(inflation_radius / resolution))
    radius_sq = (inflation_radius / resolution) ** 2
    offsets = [
        (dx, dy)
        for dy in range(-radius_cells, radius_cells + 1)
        for dx in range(-radius_cells, radius_cells + 1)
        if dx * dx + dy * dy <= radius_sq + 1e-9
    ]

    if radius_cells > 0:
        for ox, oy in occupied_indices:
            for dx, dy in offsets:
                nx = ox + dx
                ny = oy + dy
                if 0 <= nx < width and 0 <= ny < height:
                    blocked[ny * width + nx] = 1

    return blocked


def astar_search(
    blocked: Sequence[int],
    width: int,
    height: int,
    start: Cell,
    goal: Cell,
    max_expansions: int = 250_000,
) -> Optional[List[Cell]]:
    """Run optimal 8-connected A* and return cells from start to goal."""
    if len(blocked) != width * height:
        raise ValueError("Blocked grid dimensions do not match data length")

    def is_free(x: int, y: int) -> bool:
        return (
            0 <= x < width
            and 0 <= y < height
            and blocked[y * width + x] == 0
        )

    if not is_free(*start) or not is_free(*goal):
        return None
    if start == goal:
        return [start]

    neighbors = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (1, 1, math.sqrt(2.0)),
    )

    counter = itertools.count()
    open_heap = [
        (octile_heuristic(start, goal), 0.0, next(counter), start)
    ]
    came_from: dict[Cell, Cell] = {}
    g_score = {start: 0.0}
    closed = set()
    expansions = 0

    while open_heap:
        _f_score, queued_g, _order, current = heapq.heappop(open_heap)

        if current in closed:
            continue
        if queued_g > g_score.get(current, math.inf) + 1e-10:
            continue

        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path

        closed.add(current)
        expansions += 1
        if expansions > max_expansions:
            return None

        current_g = g_score[current]
        cx, cy = current

        for dx, dy, step_cost in neighbors:
            nx = cx + dx
            ny = cy + dy
            if not is_free(nx, ny):
                continue

            # Prevent diagonal corner-cutting between two blocked cells.
            if dx != 0 and dy != 0:
                if not is_free(cx + dx, cy) or not is_free(cx, cy + dy):
                    continue

            neighbor = (nx, ny)
            if neighbor in closed:
                continue

            tentative_g = current_g + step_cost
            if tentative_g + 1e-10 >= g_score.get(neighbor, math.inf):
                continue

            came_from[neighbor] = current
            g_score[neighbor] = tentative_g
            h_score = octile_heuristic(neighbor, goal)
            heapq.heappush(
                open_heap,
                (tentative_g + h_score, tentative_g, next(counter), neighbor),
            )

    return None


class GlobalPlannerNode(Node):
    """A* global planner that accepts map-frame goals and publishes Path."""

    def __init__(self) -> None:
        super().__init__("global_planner")

        # Topics: these match the uploaded project and current Gazebo test.
        self.declare_parameter("map_topic", "/map")
        self.declare_parameter("goal_topic", "/target_waypoint")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("path_topic", "/global_path")
        self.declare_parameter("map_frame", "map")

        # Initial map_T_odom for Gazebo Classic (world-frame /odom starts at spawn pose).
        # This is a fixed initial calibration, not a replacement for SLAM/EKF.
        self.declare_parameter("odom_to_map_x", 0.0)
        self.declare_parameter("odom_to_map_y", 0.0)
        self.declare_parameter("odom_to_map_yaw", 0.0)

        # Grid search and safety parameters.
        self.declare_parameter("occupied_threshold", 50)
        self.declare_parameter("allow_unknown", False)
        self.declare_parameter("inflation_radius", 0.30)
        self.declare_parameter("endpoint_snap_distance", 0.10)
        self.declare_parameter("max_search_expansions", 250000)

        # Do not recompute A* at every 20-50 Hz odometry callback.
        self.declare_parameter("replan_distance", 0.50)
        self.declare_parameter("replan_min_interval", 1.0)
        self.declare_parameter("path_republish_rate", 1.0)

        value = lambda name: self.get_parameter(name).value
        self.map_topic = str(value("map_topic"))
        self.goal_topic = str(value("goal_topic"))
        self.odom_topic = str(value("odom_topic"))
        self.path_topic = str(value("path_topic"))
        self.map_frame = str(value("map_frame"))

        self.odom_to_map_x = float(value("odom_to_map_x"))
        self.odom_to_map_y = float(value("odom_to_map_y"))
        self.odom_to_map_yaw = float(value("odom_to_map_yaw"))
        self.occupied_threshold = int(value("occupied_threshold"))
        self.allow_unknown = bool(value("allow_unknown"))
        self.inflation_radius = float(value("inflation_radius"))
        self.endpoint_snap_distance = float(value("endpoint_snap_distance"))
        self.max_search_expansions = int(value("max_search_expansions"))
        self.replan_distance = float(value("replan_distance"))
        self.replan_min_interval = float(value("replan_min_interval"))
        self.path_republish_rate = float(value("path_republish_rate"))

        if self.inflation_radius < 0.0:
            raise ValueError("inflation_radius must be >= 0")
        if self.endpoint_snap_distance < 0.0:
            raise ValueError("endpoint_snap_distance must be >= 0")
        if self.path_republish_rate <= 0.0:
            raise ValueError("path_republish_rate must be > 0")

        # Map Server publishes a latched OccupancyGrid (TRANSIENT_LOCAL).
        map_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        self.map_sub = self.create_subscription(
            OccupancyGrid,
            self.map_topic,
            self.map_callback,
            map_qos,
        )
        self.goal_sub = self.create_subscription(
            Point,
            self.goal_topic,
            self.goal_callback,
            10,
        )
        self.odom_sub = self.create_subscription(
            Odometry,
            self.odom_topic,
            self.odom_callback,
            10,
        )

        # Path is the only output of the Global Planner. The Local Planner
        # subscribes to /global_path and owns /cmd_vel.
        self.path_pub = self.create_publisher(Path, self.path_topic, 10)

        self.current_map: Optional[OccupancyGrid] = None
        self.blocked_grid: Optional[bytearray] = None
        self.current_odom: Optional[Odometry] = None
        self.current_pose_map: Optional[Tuple[float, float, float]] = None
        self.target_map: Optional[WorldPoint] = None
        self.latest_path: Optional[Path] = None
        self.last_plan_start: Optional[WorldPoint] = None
        self.last_plan_wall_time = 0.0
        self.last_map_signature = None
        self._have_logged_odom_calibration = False

        # Republish the cached path (not re-run A*) so a Local Planner that
        # starts later still receives the current global route.
        self.path_timer = self.create_timer(
            1.0 / self.path_republish_rate,
            self.republish_cached_path,
        )

        self.get_logger().info("A* Global Planner ready.")
        self.get_logger().info(
            f"Inputs: {self.map_topic}, {self.goal_topic}, {self.odom_topic}; "
            f"output: {self.path_topic}"
        )
        self.get_logger().warning(
            "Using configured initial odom-to-map offset "
            f"({self.odom_to_map_x:.2f}, {self.odom_to_map_y:.2f}, "
            f"{math.degrees(self.odom_to_map_yaw):.1f} deg). "
            "This matches the current Gazebo spawn only if map and Gazebo "
            "world axes/origins are aligned."
        )
        self.get_logger().info(
            f"A* parameters: inflation_radius={self.inflation_radius:.2f} m, "
            f"unknown_cells_blocked={not self.allow_unknown}"
        )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def map_callback(self, msg: OccupancyGrid) -> None:
        try:
            if msg.info.width <= 0 or msg.info.height <= 0:
                self.get_logger().error("Received an empty occupancy grid.")
                return
            if len(msg.data) != msg.info.width * msg.info.height:
                self.get_logger().error(
                    "Map data length does not match width x height."
                )
                return

            self.current_map = msg
            self.blocked_grid = inflate_occupancy(
                width=msg.info.width,
                height=msg.info.height,
                data=msg.data,
                resolution=msg.info.resolution,
                inflation_radius=self.inflation_radius,
                occupied_threshold=self.occupied_threshold,
                allow_unknown=self.allow_unknown,
            )

            if msg.header.frame_id and msg.header.frame_id != self.map_frame:
                self.get_logger().warning(
                    f"Map frame is '{msg.header.frame_id}', configured frame is "
                    f"'{self.map_frame}'. Publishing path in map frame '{msg.header.frame_id}'."
                )

            self.get_logger().info(
                f"Map received: {msg.info.width}x{msg.info.height}, "
                f"resolution={msg.info.resolution:.3f} m/cell, "
                f"frame='{msg.header.frame_id or self.map_frame}'."
            )
            self.try_plan("map received/updated")
        except Exception as exc:  # Keep a bad map message from killing the node.
            self.get_logger().error(f"Failed to process map: {exc}")

    def goal_callback(self, msg: Point) -> None:
        if not math.isfinite(msg.x) or not math.isfinite(msg.y):
            self.get_logger().warning("Ignoring waypoint with non-finite x/y.")
            return
        self.target_map = (float(msg.x), float(msg.y))
        self.latest_path = None
        self.last_plan_start = None
        self.get_logger().info(
            f"New goal received in map frame: x={msg.x:.3f}, y={msg.y:.3f} m."
        )
        self.try_plan("new waypoint")

    def odom_callback(self, msg: Odometry) -> None:
        self.current_odom = msg
        p = msg.pose.pose.position
        yaw_odom = quaternion_to_yaw(msg.pose.pose.orientation)
        c = math.cos(self.odom_to_map_yaw)
        s = math.sin(self.odom_to_map_yaw)

        # map_T_odom * odom_pose -> map-frame robot pose.
        map_x = self.odom_to_map_x + c * p.x - s * p.y
        map_y = self.odom_to_map_y + s * p.x + c * p.y
        map_yaw = normalize_angle(self.odom_to_map_yaw + yaw_odom)
        self.current_pose_map = (map_x, map_y, map_yaw)

        if not self._have_logged_odom_calibration:
            self.get_logger().info(
                f"Odometry received from '{msg.header.frame_id or 'unknown'}'; "
                f"initial robot pose in map frame=({map_x:.3f}, {map_y:.3f}), "
                f"yaw={math.degrees(map_yaw):.1f} deg."
            )
            self._have_logged_odom_calibration = True

        if self.target_map is None:
            return

        if self.last_plan_start is None:
            self.try_plan("first odometry received")
            return

        moved = math.hypot(
            map_x - self.last_plan_start[0],
            map_y - self.last_plan_start[1],
        )
        elapsed = time.monotonic() - self.last_plan_wall_time
        if moved >= self.replan_distance and elapsed >= self.replan_min_interval:
            self.try_plan(f"robot moved {moved:.2f} m")

    # ------------------------------------------------------------------
    # Coordinate conversions
    # ------------------------------------------------------------------

    def map_origin_yaw(self) -> float:
        return quaternion_to_yaw(self.current_map.info.origin.orientation)

    def world_to_grid(self, x: float, y: float) -> Cell:
        info = self.current_map.info
        origin_x = info.origin.position.x
        origin_y = info.origin.position.y
        origin_yaw = self.map_origin_yaw()

        dx = x - origin_x
        dy = y - origin_y
        c = math.cos(origin_yaw)
        s = math.sin(origin_yaw)

        # Rotate world delta by -origin_yaw into map-grid coordinates.
        local_x = c * dx + s * dy
        local_y = -s * dx + c * dy
        return (
            int(math.floor(local_x / info.resolution)),
            int(math.floor(local_y / info.resolution)),
        )

    def grid_to_world(self, cell: Cell) -> WorldPoint:
        info = self.current_map.info
        local_x = (cell[0] + 0.5) * info.resolution
        local_y = (cell[1] + 0.5) * info.resolution
        origin_yaw = self.map_origin_yaw()
        c = math.cos(origin_yaw)
        s = math.sin(origin_yaw)

        return (
            info.origin.position.x + c * local_x - s * local_y,
            info.origin.position.y + s * local_x + c * local_y,
        )

    def cell_is_free(self, cell: Cell) -> bool:
        if self.current_map is None or self.blocked_grid is None:
            return False
        x, y = cell
        width = self.current_map.info.width
        height = self.current_map.info.height
        return (
            0 <= x < width
            and 0 <= y < height
            and self.blocked_grid[y * width + x] == 0
        )

    def nearest_free_cell(self, requested: Cell) -> Optional[Cell]:
        """Snap only a very small amount to account for grid quantization."""
        if self.cell_is_free(requested):
            return requested

        resolution = self.current_map.info.resolution
        max_cells = int(math.ceil(self.endpoint_snap_distance / resolution))
        max_distance_sq = (self.endpoint_snap_distance / resolution) ** 2
        best = None
        best_sq = math.inf
        rx, ry = requested

        for dy in range(-max_cells, max_cells + 1):
            for dx in range(-max_cells, max_cells + 1):
                distance_sq = dx * dx + dy * dy
                if distance_sq > max_distance_sq + 1e-9:
                    continue
                candidate = (rx + dx, ry + dy)
                if self.cell_is_free(candidate) and distance_sq < best_sq:
                    best = candidate
                    best_sq = distance_sq

        if best is not None:
            snapped_m = math.sqrt(best_sq) * resolution
            self.get_logger().warning(
                f"Endpoint cell {requested} is blocked; using nearby free cell "
                f"{best} ({snapped_m:.2f} m away)."
            )
        return best

    # ------------------------------------------------------------------
    # Path creation and planning
    # ------------------------------------------------------------------

    def create_path_message(self, cells: Sequence[Cell]) -> Path:
        path = Path()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = (
            self.current_map.header.frame_id or self.map_frame
        )

        world_points = [self.grid_to_world(cell) for cell in cells]
        for index, (x, y) in enumerate(world_points):
            if len(world_points) > 1:
                if index < len(world_points) - 1:
                    nx, ny = world_points[index + 1]
                    yaw = math.atan2(ny - y, nx - x)
                else:
                    px, py = world_points[index - 1]
                    yaw = math.atan2(y - py, x - px)
            else:
                yaw = self.current_pose_map[2]

            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.position.z = 0.0
            pose.pose.orientation.x = 0.0
            pose.pose.orientation.y = 0.0
            pose.pose.orientation.z = math.sin(yaw / 2.0)
            pose.pose.orientation.w = math.cos(yaw / 2.0)
            path.poses.append(pose)

        return path

    def publish_empty_path(self, reason: str) -> None:
        empty = Path()
        empty.header.stamp = self.get_clock().now().to_msg()
        empty.header.frame_id = (
            self.current_map.header.frame_id
            if self.current_map is not None and self.current_map.header.frame_id
            else self.map_frame
        )
        self.path_pub.publish(empty)
        self.latest_path = None
        self.get_logger().warning(f"No global path published: {reason}")

    def try_plan(self, reason: str) -> None:
        if self.current_map is None or self.blocked_grid is None:
            return
        if self.current_pose_map is None:
            return
        if self.target_map is None:
            return

        try:
            start_world = (self.current_pose_map[0], self.current_pose_map[1])
            goal_world = self.target_map
            # Throttle retries after a failed plan. A new goal/map update still
            # calls this function immediately; odometry alone only replans
            # after the robot has moved by replan_distance.
            self.last_plan_start = start_world
            self.last_plan_wall_time = time.monotonic()
            requested_start = self.world_to_grid(*start_world)
            requested_goal = self.world_to_grid(*goal_world)

            width = self.current_map.info.width
            height = self.current_map.info.height
            for label, cell in (("start", requested_start), ("goal", requested_goal)):
                if not (0 <= cell[0] < width and 0 <= cell[1] < height):
                    self.publish_empty_path(
                        f"{label} point {cell} is outside the {width}x{height} map"
                    )
                    return

            start = self.nearest_free_cell(requested_start)
            goal = self.nearest_free_cell(requested_goal)
            if start is None:
                self.publish_empty_path(
                    "robot start is occupied/inflated or too close to an obstacle"
                )
                return
            if goal is None:
                self.publish_empty_path(
                    "goal is occupied/inflated or too close to an obstacle"
                )
                return

            cells = astar_search(
                blocked=self.blocked_grid,
                width=width,
                height=height,
                start=start,
                goal=goal,
                max_expansions=self.max_search_expansions,
            )
            if not cells:
                self.publish_empty_path("A* found no collision-free path")
                return

            path_msg = self.create_path_message(cells)
            self.path_pub.publish(path_msg)
            self.latest_path = path_msg
            distance_m = 0.0
            for i in range(1, len(path_msg.poses)):
                a = path_msg.poses[i - 1].pose.position
                b = path_msg.poses[i].pose.position
                distance_m += math.hypot(b.x - a.x, b.y - a.y)

            self.get_logger().info(
                f"A* success ({reason}): {len(cells)} poses, "
                f"path length={distance_m:.2f} m, "
                f"start={start_world}, goal={goal_world}, "
                f"frame='{path_msg.header.frame_id}'."
            )
        except Exception as exc:
            self.publish_empty_path(f"planner exception: {exc}")
            self.get_logger().error(f"Global planning exception: {exc}")

    def republish_cached_path(self) -> None:
        if self.latest_path is not None and self.latest_path.poses:
            # Refresh only the top-level stamp; path geometry remains unchanged.
            self.latest_path.header.stamp = self.get_clock().now().to_msg()
            for pose in self.latest_path.poses:
                pose.header.stamp = self.latest_path.header.stamp
            self.path_pub.publish(self.latest_path)


def normalize_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GlobalPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()