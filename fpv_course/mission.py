import math
from dataclasses import dataclass, field
from enum import Enum, auto

import numpy as np

from .follower import follow_command
from .metrics import MissionMetrics
from .path_utils import SMOOTHING_MODES, line_cells, line_of_sight, smooth_path
from .planner import VARIANTS, plan
from .safety import SafetyConfig, follow_speed, is_critical

DEFAULT_ROUTE = (
    (5.2, -0.4),
    (8.1, 1.4),
    (8.2, 0.2),
    (5.8, -1.1),
    (5.1, 0.5),
)


@dataclass(frozen=True)
class MissionConfig:
    route: tuple = DEFAULT_ROUTE
    route_sign: float = -1.0
    variant: str = "B"
    smoothing: str = "converge"
    safe_distance: float = 0.7
    base_speed: float = 0.6
    goal_tolerance: float = 0.2
    waypoint_radius: float = 0.2
    snap_radius: float = 1.0
    unknown_blocked: bool = False
    unknown_cost: float = 2.0
    map_margin: float = 1.0
    max_yaw_rate: float = 0.5
    align_threshold: float = 0.25
    critical_distance: float = 0.6
    front_half_angle_deg: float = 45.0
    slow_radius: float = 0.8
    min_speed: float = 0.1
    lidar_range_min: float = 0.5
    lidar_range_max: float = 10.0
    stop_hold: float = 1.5
    point_hold: float = 1.0
    replan_period: float = 1.0
    replan_timeout: float = 30.0
    map_timeout: float = 60.0
    max_replans: int = 50
    goal_timeout: float = 300.0
    mission_timeout: float = 1200.0
    sensor_timeout: float = 5.0
    takeoff_timeout: float = 120.0
    min_flight_altitude: float = 1.7
    experiment: str = "T1"
    results_csv: str = "results/runs.csv"

    def __post_init__(self):
        if not self.route:
            raise ValueError("route must not be empty")
        if self.variant not in VARIANTS:
            raise ValueError(f"unknown planner variant: {self.variant}")
        if self.smoothing not in SMOOTHING_MODES:
            raise ValueError(f"unknown smoothing mode: {self.smoothing}")
        if self.base_speed <= 0.0:
            raise ValueError("base_speed must be positive")
        if self.goal_tolerance <= 0.0:
            raise ValueError("goal_tolerance must be positive")
        if self.safe_distance < 0.0:
            raise ValueError("safe_distance must not be negative")
        if self.unknown_cost < 1.0:
            raise ValueError("unknown_cost must not be below 1.0")
        for name in (
            "goal_timeout",
            "mission_timeout",
            "sensor_timeout",
            "takeoff_timeout",
            "replan_timeout",
            "map_timeout",
        ):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")

    def safety(self):
        return SafetyConfig(
            critical_distance=self.critical_distance,
            slow_radius=self.slow_radius,
            min_speed=self.min_speed,
            lidar_range_min=self.lidar_range_min,
            lidar_range_max=self.lidar_range_max,
        )


class Phase(Enum):
    PLANNING = auto()
    FOLLOWING = auto()
    HOLDING = auto()
    DONE = auto()
    FAILED = auto()


@dataclass
class Step:
    vx: float = 0.0
    wz: float = 0.0
    finished: bool = False
    failed: str = ""
    new_path: bool = False
    events: list = field(default_factory=list)


class Mission:

    def __init__(self, config, started_at=None):
        self.config = config
        self.safety = config.safety()
        self.metrics = MissionMetrics(
            experiment=config.experiment,
            variant=config.variant,
            smoothing=config.smoothing,
            base_speed=config.base_speed,
            safe_distance=config.safe_distance,
            goal_tolerance=config.goal_tolerance,
        )
        self._started_at = started_at
        self._begun = False
        self._cost_map = None
        self._published = []
        self.phase = Phase.PLANNING
        self.failure = ""
        self.goals = []
        self.goal_index = 0
        self.waypoints = []
        self.waypoint_index = 0
        self.plan_grid = None
        self._inflated = None
        self._inflated_key = None
        self._hold_until = 0.0
        self._hold_next = Phase.PLANNING
        self._replan_pending = False
        self._replan_since = None
        self._last_attempt = None
        self._goal_started = None
        self._map_wait_since = None

    def step(
        self,
        now,
        pose,
        grid,
        transform,
        scan_min,
        front_min,
        odometry_age=0.0,
        lidar_age=0.0,
    ):
        events = []
        config = self.config

        if pose is None:
            return self._fail("odometry_lost", events)

        if not self._begun:
            self._begin(now, pose, events)

        self.metrics.add_position(pose.x, pose.y)
        self.metrics.add_lidar_distance(scan_min)
        self.metrics.add_sample(now, pose.x, pose.y, scan_min)

        if self.phase is Phase.DONE:
            return Step(finished=True, events=events)
        if self.phase is Phase.FAILED:
            return Step(failed=self.failure, events=events)

        if odometry_age > config.sensor_timeout:
            return self._fail("odometry_lost", events)
        if lidar_age > config.sensor_timeout:
            return self._fail("lidar_lost", events)
        if now - self.metrics.started_at > config.mission_timeout:
            return self._fail("mission_timeout", events)

        if grid is None or transform is None:
            return self._wait_for_map(now, events)

        self._map_wait_since = None
        pose_map = transform.apply_pose(pose)

        if self.phase is Phase.HOLDING:
            if now >= self._hold_until:
                self.phase = self._hold_next
            return Step(events=events)

        inflated = self._inflate(grid, pose_map, transform)

        if self.phase is Phase.PLANNING:
            return self._plan(now, pose, pose_map, transform, inflated, events)

        return self._follow(
            now, pose, pose_map, inflated, transform, front_min, events
        )

    def finish(self, now, landed):
        self.metrics.finish(now, landed and self.phase is Phase.DONE)

    def path_in_map(self, transform):
        return [transform.apply(*point) for point in self._published]

    def _begin(self, now, pose, events):
        config = self.config
        self.goals = [
            (
                pose.x + config.route_sign * delta_x,
                pose.y + config.route_sign * delta_y,
            )
            for delta_x, delta_y in config.route
        ]
        self._begun = True
        start = self._started_at if self._started_at is not None else now
        self.metrics.start(start)
        self._goal_started = now
        events.append(
            f"Mission started: {len(self.goals)} goals, "
            f"start=({pose.x:.2f}, {pose.y:.2f}), "
            f"sign={config.route_sign:+.0f}"
        )

    def _wait_for_map(self, now, events):
        if self._map_wait_since is None:
            self._map_wait_since = now
            events.append("Waiting for map and map->odom transform")

        if now - self._map_wait_since > self.config.map_timeout:
            return self._fail("no_map", events)

        return Step(events=events)

    def _fail(self, reason, events):
        self.phase = Phase.FAILED
        self.failure = reason
        events.append(f"Mission failed: {reason}")
        return Step(failed=reason, events=events)

    def _inflate(self, grid, pose_map, transform):
        key = (id(grid), self.goal_index)

        if key != self._inflated_key:
            goal_map = transform.apply(*self.goals[self.goal_index])
            extended = grid.extended_to(
                [(pose_map.x, pose_map.y), goal_map], self.config.map_margin
            )
            self._inflated = extended.inflate(
                self.config.safe_distance,
                unknown_blocked=self.config.unknown_blocked,
            )
            self._cost_map = np.where(
                extended.unknown_mask(), self.config.unknown_cost, 1.0
            )
            self._inflated_key = key

        return self._inflated

    def _start_cell(self, inflated, cell):
        if inflated.is_free(*cell):
            return cell
        return inflated.nearest_free(*cell, self.config.snap_radius)

    def _plan(self, now, pose, pose_map, transform, inflated, events):
        config = self.config

        if (
            self._last_attempt is not None
            and now - self._last_attempt < config.replan_period
        ):
            return Step(events=events)

        self._last_attempt = now

        goal_map = transform.apply(*self.goals[self.goal_index])
        goal_cell = inflated.world_to_cell(*goal_map)
        start_cell = inflated.world_to_cell(pose_map.x, pose_map.y)

        if not inflated.is_free(*goal_cell):
            return self._fail("goal_blocked", events)

        start_used = self._start_cell(inflated, start_cell)
        if start_used is None:
            return self._plan_failed("start_blocked", now, events)

        result = plan(
            inflated,
            start_used,
            goal_cell,
            VARIANTS[config.variant],
            self._cost_map,
        )
        if not result.found:
            return self._plan_failed(result.status, now, events)

        smoothed = smooth_path(
            inflated, result.path, config.smoothing, self._cost_map
        )
        if not self._verified(inflated, smoothed):
            return self._plan_failed("verification", now, events)

        waypoints = inflated.cells_to_world(smoothed[1:])
        waypoints = waypoints[:-1] + [goal_map] if waypoints else [goal_map]

        to_odom = transform.inverse()
        waypoints = [to_odom.apply(*point) for point in waypoints]

        replan = self._replan_pending
        self.metrics.add_plan(result, smoothed, inflated.resolution, replan)
        self._replan_pending = False
        self._replan_since = None
        self._last_attempt = None

        self._published = [(pose.x, pose.y)] + waypoints
        self.waypoints = waypoints
        self.waypoint_index = 0
        self.plan_grid = inflated
        self.phase = Phase.FOLLOWING

        label = "Replan" if replan else "Plan"
        events.append(
            f"{label} for goal {self.goal_index + 1}/{len(self.goals)}: "
            f"{len(smoothed)} points, {result.expanded} cells expanded, "
            f"{result.planning_time_ms:.1f} ms"
        )

        return Step(new_path=True, events=events)

    def _plan_failed(self, reason, now, events):
        if self._replan_since is None:
            self._replan_since = now
            events.append(f"Planning failed: {reason}, waiting for map update")

        if now - self._replan_since > self.config.replan_timeout:
            return self._fail("no_path", events)

        return Step(events=events)

    def _verified(self, inflated, smoothed):
        return all(
            line_of_sight(inflated, cell_a, cell_b)
            for cell_a, cell_b in zip(smoothed, smoothed[1:])
        )

    def _start_hold(self, now, duration, replan, message, events):
        if replan:
            if self.metrics.replans >= self.config.max_replans:
                return self._fail("too_many_replans", events)
            self._replan_pending = True
            self._replan_since = now

        self.phase = Phase.HOLDING
        self._hold_until = now + duration
        self._hold_next = Phase.PLANNING
        self._last_attempt = None

        if message:
            events.append(message)

        return Step(events=events)

    def _route_blocked(self, pose_map, inflated, transform):
        if self.plan_grid is None:
            return False

        remaining = self.waypoints[self.waypoint_index:]
        points = [(pose_map.x, pose_map.y)]
        points += [transform.apply(*point) for point in remaining]
        cells = [inflated.world_to_cell(*point) for point in points]

        for cell_a, cell_b in zip(cells, cells[1:]):
            for row, col in line_cells(cell_a, cell_b):
                if inflated.is_free(row, col):
                    continue
                if not inflated.in_bounds(row, col):
                    continue
                if self._was_free(inflated, row, col):
                    return True

        return False

    def _was_free(self, inflated, row, col):
        x, y = inflated.cell_to_world(row, col)
        old_row, old_col = self.plan_grid.world_to_cell(x, y)
        if self.plan_grid.in_bounds(old_row, old_col):
            return self.plan_grid.is_free(old_row, old_col)
        return not self.config.unknown_blocked

    def _follow(
        self, now, pose, pose_map, inflated, transform, front_min, events
    ):
        config = self.config

        if now - self._goal_started > config.goal_timeout:
            return self._fail("goal_timeout", events)

        if is_critical(front_min, self.safety):
            return self._start_hold(
                now,
                config.stop_hold,
                True,
                f"Obstacle ahead at {front_min:.2f} m: stop, cancel path, replan",
                events,
            )

        if self._route_blocked(pose_map, inflated, transform):
            return self._start_hold(
                now,
                config.stop_hold,
                True,
                "Route blocked by map change: stop, cancel path, replan",
                events,
            )

        last = len(self.waypoints) - 1

        while (
            self.waypoint_index < last
            and self._distance(
                pose, self.waypoints[self.waypoint_index]
            )
            <= config.waypoint_radius
        ):
            self.waypoint_index += 1

        target_odom = self.waypoints[self.waypoint_index]
        distance = self._distance(pose, target_odom)
        target = transform.apply(*target_odom)

        if self.waypoint_index == last:
            if distance <= config.goal_tolerance:
                return self._goal_reached(now, pose, events)
            speed = follow_speed(distance, config.base_speed, self.safety)
        else:
            speed = config.base_speed

        linear, angular = follow_command(
            pose_map, target, speed, config.max_yaw_rate, config.align_threshold
        )

        return Step(vx=linear, wz=angular, events=events)

    def _distance(self, pose, point):
        return math.hypot(point[0] - pose.x, point[1] - pose.y)

    def _goal_reached(self, now, pose, events):
        goal = self.goals[self.goal_index]
        self.metrics.add_point_error(goal, (pose.x, pose.y))
        error = self.metrics.point_errors[-1]
        events.append(
            f"Goal {self.goal_index + 1}/{len(self.goals)} reached, "
            f"error {error:.2f} m"
        )

        self.goal_index += 1

        if self.goal_index >= len(self.goals):
            self.phase = Phase.DONE
            events.append("Mission complete")
            return Step(finished=True, events=events)

        self._goal_started = now
        return self._start_hold(now, self.config.point_hold, False, "", events)