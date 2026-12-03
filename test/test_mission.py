import math

import numpy as np
import pytest

from fpv_course.grid import OCCUPIED, UNKNOWN, GridMap
from fpv_course.mission import Mission, MissionConfig, Phase
from fpv_course.transform import Pose2D, Transform2D

DT = 0.2
RESOLUTION = 0.05


def room(size=10.0, walls=()):
    cells_count = int(size / RESOLUTION)
    cells = np.zeros((cells_count, cells_count), dtype=np.int16)
    grid = GridMap(cells, RESOLUTION, -size / 2, -size / 2)
    for x_min, x_max, y_min, y_max in walls:
        row_a, col_a = grid.world_to_cell(x_min, y_min)
        row_b, col_b = grid.world_to_cell(x_max, y_max)
        cells[row_a:row_b + 1, col_a:col_b + 1] = OCCUPIED
    return grid


def make_config(**overrides):
    values = dict(
        route=((2.0, 0.0), (2.0, 2.0)),
        route_sign=1.0,
        safe_distance=0.3,
        base_speed=0.6,
        goal_tolerance=0.2,
        stop_hold=1.0,
        point_hold=0.4,
        replan_timeout=3.0,
        map_timeout=5.0,
    )
    values.update(overrides)
    return MissionConfig(**values)


class Simulation:

    def __init__(self, config, grid, pose=None, transform=None):
        self.mission = Mission(config)
        self.grid = grid
        self.pose = pose or Pose2D(0.0, 0.0, 0.0)
        self.transform = transform or Transform2D()
        self.now = 0.0
        self.front = None
        self.scan = None
        self.speeds = []
        self.events = []
        self.last = None

    def tick(self):
        self.last = self.mission.step(
            self.now, self.pose, self.grid, self.transform, self.scan, self.front
        )
        self.events.extend(self.last.events)
        self.speeds.append(self.last.vx)
        yaw = self.pose.yaw + self.last.wz * DT
        x = self.pose.x + self.last.vx * math.cos(yaw) * DT
        y = self.pose.y + self.last.vx * math.sin(yaw) * DT
        self.pose = Pose2D(x, y, yaw)
        self.now += DT
        return self.last

    def run(self, steps, until=None):
        for _ in range(steps):
            result = self.tick()
            if result.finished or result.failed:
                break
            if until is not None and until(self):
                break
        return self.last


def test_config_validation():
    with pytest.raises(ValueError):
        MissionConfig(route=())
    with pytest.raises(ValueError):
        MissionConfig(variant="Z")
    with pytest.raises(ValueError):
        MissionConfig(smoothing="fast")
    with pytest.raises(ValueError):
        MissionConfig(base_speed=0.0)
    with pytest.raises(ValueError):
        MissionConfig(goal_tolerance=0.0)
    with pytest.raises(ValueError):
        MissionConfig(safe_distance=-1.0)
    with pytest.raises(ValueError):
        MissionConfig(unknown_cost=0.5)
    with pytest.raises(ValueError):
        MissionConfig(mission_timeout=0.0)
    with pytest.raises(ValueError):
        MissionConfig(sensor_timeout=0.0)


def test_goals_use_sign_and_start_position():
    config = make_config(route=((1.0, 2.0),), route_sign=-1.0)
    mission = Mission(config)
    mission.step(0.0, Pose2D(3.0, 4.0, 0.0), room(), Transform2D(), None, None)
    assert mission.goals == [(2.0, 2.0)]


def test_completes_open_room_route():
    simulation = Simulation(make_config(), room())
    result = simulation.run(2000)
    assert result.finished
    simulation.mission.finish(simulation.now, True)
    metrics = simulation.mission.metrics
    assert metrics.success
    assert len(metrics.point_errors) == 2
    assert metrics.max_point_error_m <= 0.2 + 1e-6
    assert metrics.replans == 0
    assert metrics.planned_length_m == pytest.approx(4.0, abs=0.4)
    assert metrics.actual_distance_m >= 3.5
    assert metrics.mission_time_s > 0.0


def test_speed_never_exceeds_base_speed():
    simulation = Simulation(make_config(base_speed=0.4), room())
    simulation.run(2000)
    assert max(simulation.speeds) <= 0.4 + 1e-9
    assert max(simulation.speeds) > 0.0


def test_zero_command_when_finished():
    simulation = Simulation(make_config(), room())
    result = simulation.run(2000)
    assert result.vx == 0.0
    assert result.wz == 0.0


def test_stops_at_intermediate_goal():
    simulation = Simulation(make_config(), room())
    simulation.run(2000, until=lambda sim: sim.mission.goal_index == 1)
    assert simulation.mission.phase is Phase.HOLDING
    holding = simulation.tick()
    assert holding.vx == 0.0
    assert holding.wz == 0.0


def test_route_goes_around_wall_keeping_safe_distance():
    walls = [(0.9, 1.1, -3.0, 1.0)]
    grid = room(walls=walls)
    config = make_config(route=((2.0, 0.0),), safe_distance=0.4)
    simulation = Simulation(config, grid)
    positions = []
    for _ in range(3000):
        result = simulation.tick()
        positions.append((simulation.pose.x, simulation.pose.y))
        if result.finished or result.failed:
            break
    assert result.finished
    for x, y in positions:
        in_wall_zone = 0.9 - 0.25 < x < 1.1 + 0.25 and -3.0 < y < 1.0 + 0.25
        assert not in_wall_zone
    assert max(y for _, y in positions) > 1.0


def test_dynamic_obstacle_triggers_stop_and_replan():
    grid = room()
    config = make_config(route=((3.0, 0.0),))
    simulation = Simulation(config, grid)
    simulation.run(400, until=lambda sim: sim.pose.x > 1.0)
    assert simulation.pose.x > 1.0

    obstacle = room(walls=[(1.9, 2.1, -1.0, 1.0)])
    simulation.grid = obstacle
    stopped = []
    for _ in range(40):
        result = simulation.tick()
        if simulation.mission.phase is Phase.HOLDING:
            stopped.append(result)
            break
    assert stopped
    assert stopped[0].vx == 0.0
    assert any("blocked" in event for event in simulation.events)

    positions = []
    for _ in range(3000):
        result = simulation.tick()
        positions.append((simulation.pose.x, simulation.pose.y))
        if result.finished or result.failed:
            break
    assert result.finished
    assert simulation.mission.metrics.replans == 1
    for x, y in positions:
        assert not (1.8 < x < 2.2 and -1.0 < y < 1.0)


def test_unchanged_map_does_not_cause_replan():
    simulation = Simulation(make_config(), room())
    simulation.run(2000)
    assert simulation.mission.metrics.replans == 0


def test_critical_front_distance_stops_and_replans():
    simulation = Simulation(make_config(route=((3.0, 0.0),)), room())
    simulation.run(400, until=lambda sim: sim.pose.x > 0.5)
    simulation.front = 0.4
    result = simulation.tick()
    assert result.vx == 0.0
    assert simulation.mission.phase is Phase.HOLDING
    simulation.front = None
    result = simulation.run(3000)
    assert result.finished
    assert simulation.mission.metrics.replans == 1


def test_too_many_replans_fails():
    config = make_config(route=((3.0, 0.0),), max_replans=1, stop_hold=0.4)
    simulation = Simulation(config, room())
    simulation.front = 0.4
    result = simulation.run(3000)
    assert result.failed == "too_many_replans"


def test_missing_map_times_out():
    simulation = Simulation(make_config(map_timeout=1.0), None)
    result = simulation.run(100)
    assert result.failed == "no_map"
    assert simulation.mission.metrics.success is False


def test_missing_transform_waits():
    simulation = Simulation(make_config(map_timeout=100.0), room())
    simulation.transform = None
    for _ in range(10):
        result = simulation.tick()
    assert result.vx == 0.0
    assert not result.failed
    assert any("Waiting" in event for event in simulation.events)


def test_map_arriving_later_starts_mission():
    simulation = Simulation(make_config(map_timeout=100.0), None)
    for _ in range(5):
        simulation.tick()
    simulation.grid = room()
    result = simulation.run(3000)
    assert result.finished


def test_goal_in_obstacle_fails():
    grid = room(walls=[(1.0, 3.0, -2.0, 2.0)])
    config = make_config(route=((2.0, 0.0),), safe_distance=0.2)
    simulation = Simulation(config, grid)
    result = simulation.run(50)
    assert result.failed == "goal_blocked"


def test_no_path_fails_after_timeout():
    walls = [(-5.0, 5.0, 0.9, 1.1)]
    grid = room(walls=walls)
    config = make_config(route=((0.0, 3.0),), safe_distance=0.2, replan_timeout=2.0)
    simulation = Simulation(config, grid)
    result = simulation.run(200)
    assert result.failed == "no_path"
    assert any("Planning failed" in event for event in simulation.events)


def test_goal_outside_known_map_is_planned_with_unknown_free():
    grid = room(size=4.0)
    config = make_config(route=((3.0, 0.0),))
    simulation = Simulation(config, grid)
    result = simulation.run(3000)
    assert result.finished


def test_goal_outside_known_map_blocked_when_unknown_blocked():
    grid = room(size=4.0)
    config = make_config(route=((3.0, 0.0),), unknown_blocked=True)
    simulation = Simulation(config, grid)
    result = simulation.run(100)
    assert result.failed == "goal_blocked"


def test_map_to_odom_offset_is_applied():
    grid = room()
    transform = Transform2D(1.0, 0.5, 0.0)
    config = make_config(route=((2.0, 0.0),))
    simulation = Simulation(config, grid, transform=transform)
    result = simulation.run(2000)
    assert result.finished
    assert simulation.pose.x == pytest.approx(2.0, abs=0.25)
    assert simulation.pose.y == pytest.approx(0.0, abs=0.25)


def test_min_lidar_distance_is_recorded():
    simulation = Simulation(make_config(), room())
    simulation.scan = 1.3
    simulation.tick()
    simulation.scan = 0.9
    simulation.tick()
    assert simulation.mission.metrics.min_lidar_distance_m == pytest.approx(0.9)


def test_goal_timeout_fails():
    config = make_config(route=((3.0, 0.0),), goal_timeout=1.0)
    simulation = Simulation(config, room())
    result = simulation.run(200)
    assert result.failed == "goal_timeout"


def test_finished_mission_keeps_returning_finished():
    simulation = Simulation(make_config(), room())
    simulation.run(2000)
    again = simulation.tick()
    assert again.finished


def test_waypoints_follow_map_to_odom_drift():
    grid = room()
    config = make_config(route=((3.0, 0.0),))
    simulation = Simulation(config, grid)
    simulation.run(400, until=lambda sim: sim.pose.x > 1.0)
    simulation.transform = Transform2D(0.4, -0.3, 0.05)
    result = simulation.run(3000)
    assert result.finished
    metrics = simulation.mission.metrics
    assert metrics.max_point_error_m <= 0.2 + 1e-6


def test_finish_marks_success_only_when_landed():
    simulation = Simulation(make_config(), room())
    simulation.run(2000)
    simulation.mission.finish(simulation.now, False)
    assert simulation.mission.metrics.success is False


def test_finish_after_failure_is_not_success():
    simulation = Simulation(make_config(map_timeout=1.0), None)
    simulation.run(100)
    simulation.mission.finish(simulation.now, True)
    assert simulation.mission.metrics.success is False


def test_mission_time_counts_from_flight_start():
    mission = Mission(make_config(), started_at=-5.0)
    mission.step(0.0, Pose2D(0.0, 0.0, 0.0), room(), Transform2D(), None, None)
    mission.finish(10.0, True)
    assert mission.metrics.mission_time_s == pytest.approx(15.0)


def test_missing_pose_fails_with_odometry_lost():
    mission = Mission(make_config())
    result = mission.step(0.0, None, room(), Transform2D(), None, None)
    assert result.failed == "odometry_lost"


def test_stale_odometry_fails():
    mission = Mission(make_config(sensor_timeout=2.0))
    result = mission.step(
        0.0,
        Pose2D(0.0, 0.0, 0.0),
        room(),
        Transform2D(),
        None,
        None,
        odometry_age=3.0,
    )
    assert result.failed == "odometry_lost"


def test_stale_lidar_fails():
    mission = Mission(make_config(sensor_timeout=2.0))
    result = mission.step(
        0.0,
        Pose2D(0.0, 0.0, 0.0),
        room(),
        Transform2D(),
        None,
        None,
        lidar_age=3.0,
    )
    assert result.failed == "lidar_lost"


def test_fresh_sensors_do_not_fail():
    mission = Mission(make_config(sensor_timeout=2.0))
    result = mission.step(
        0.0,
        Pose2D(0.0, 0.0, 0.0),
        room(),
        Transform2D(),
        None,
        None,
        odometry_age=0.5,
        lidar_age=0.5,
    )
    assert not result.failed


def test_mission_timeout_fails():
    config = make_config(route=((3.0, 0.0),), mission_timeout=2.0)
    simulation = Simulation(config, room())
    result = simulation.run(200)
    assert result.failed == "mission_timeout"


def test_mission_timeout_counts_from_flight_start():
    config = make_config(route=((3.0, 0.0),), mission_timeout=2.0)
    mission = Mission(config, started_at=-10.0)
    result = mission.step(
        0.0, Pose2D(0.0, 0.0, 0.0), room(), Transform2D(), None, None
    )
    assert result.failed == "mission_timeout"


def test_plan_step_flags_new_path_and_publishes_it():
    mission = Mission(make_config(route=((3.0, 0.0),)))
    pose = Pose2D(0.0, 0.0, 0.0)
    first = mission.step(0.0, pose, room(), Transform2D(), None, None)
    assert first.new_path
    path = mission.path_in_map(Transform2D())
    assert path[0] == pytest.approx((0.0, 0.0))
    assert path[-1] == pytest.approx((3.0, 0.0))
    second = mission.step(0.2, pose, room(), Transform2D(), None, None)
    assert not second.new_path


def test_published_path_uses_current_transform():
    mission = Mission(make_config(route=((3.0, 0.0),)))
    mission.step(0.0, Pose2D(0.0, 0.0, 0.0), room(), Transform2D(), None, None)
    shifted = mission.path_in_map(Transform2D(1.0, 2.0, 0.0))
    assert shifted[0] == pytest.approx((1.0, 2.0))
    assert shifted[-1] == pytest.approx((4.0, 2.0))


def unknown_band_grid():
    grid = room()
    row_a, col_a = grid.world_to_cell(1.0, -1.0)
    row_b, col_b = grid.world_to_cell(3.0, 1.0)
    grid.cells[row_a:row_b + 1, col_a:col_b + 1] = UNKNOWN
    return grid


def test_unknown_cells_with_unit_cost_are_crossed():
    config = make_config(route=((4.0, 0.0),), unknown_cost=1.0)
    mission = Mission(config)
    mission.step(
        0.0, Pose2D(0.0, 0.0, 0.0), unknown_band_grid(), Transform2D(), None, None
    )
    path = mission.path_in_map(Transform2D())
    assert len(path) == 2


def test_unknown_cells_with_high_cost_are_avoided():
    config = make_config(route=((4.0, 0.0),), unknown_cost=5.0)
    mission = Mission(config)
    mission.step(
        0.0, Pose2D(0.0, 0.0, 0.0), unknown_band_grid(), Transform2D(), None, None
    )
    path = mission.path_in_map(Transform2D())
    assert len(path) > 2
    assert max(abs(y) for _, y in path) > 1.0


def test_metrics_record_experiment_parameters():
    config = make_config(base_speed=0.4, safe_distance=0.3, experiment="T5a")
    mission = Mission(config)
    row = mission.metrics.to_row()
    assert row["experiment"] == "T5a"
    assert row["base_speed_mps"] == 0.4
    assert row["safe_distance_m"] == 0.3
    assert row["variant"] == "B"
    assert row["smoothing"] == "converge"
    assert row["goal_tolerance_m"] == 0.2