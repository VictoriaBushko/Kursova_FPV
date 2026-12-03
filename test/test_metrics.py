import csv
import math
from types import SimpleNamespace

import pytest

from fpv_course.metrics import (
    CSV_FIELDS,
    TRAJECTORY_FIELDS,
    MissionMetrics,
    append_csv,
    point_error,
    write_csv,
    write_trajectory,
)


def fake_plan(time_ms=2.0, expanded=10, straight=3, diagonal=2):
    return SimpleNamespace(
        planning_time_ms=time_ms,
        expanded=expanded,
        straight_moves=straight,
        diagonal_moves=diagonal,
    )


def test_point_error_formula():
    assert point_error((0.0, 0.0), (3.0, 4.0)) == pytest.approx(5.0)
    assert point_error((1.0, 1.0), (1.0, 1.0)) == 0.0


def test_initial_values():
    metrics = MissionMetrics()
    assert metrics.replans == 0
    assert metrics.success is False
    assert math.isinf(metrics.min_lidar_distance_m)
    assert metrics.mean_point_error_m == 0.0
    assert metrics.max_point_error_m == 0.0


def test_add_plan_accumulates_values():
    metrics = MissionMetrics()
    path = [(0, 0), (0, 10), (10, 10)]
    metrics.add_plan(fake_plan(), path, 0.05)
    metrics.add_plan(fake_plan(time_ms=3.0, expanded=5), path, 0.05)
    assert metrics.planning_time_ms == pytest.approx(5.0)
    assert metrics.expanded_cells == 15
    assert metrics.planned_length_m == pytest.approx(2.0)
    assert metrics.turns_after_smoothing == 2
    assert metrics.straight_moves == 6
    assert metrics.diagonal_moves == 4
    assert metrics.replans == 0


def test_add_plan_counts_replans():
    metrics = MissionMetrics()
    path = [(0, 0), (0, 1)]
    metrics.add_plan(fake_plan(), path, 0.05)
    metrics.add_plan(fake_plan(), path, 0.05, replan=True)
    assert metrics.replans == 1


def test_replan_adds_time_but_not_path_statistics():
    metrics = MissionMetrics()
    path = [(0, 0), (0, 10), (10, 10)]
    metrics.add_plan(fake_plan(), path, 0.05)
    length = metrics.planned_length_m
    turns = metrics.turns_after_smoothing
    metrics.add_plan(fake_plan(time_ms=4.0, expanded=7), path, 0.05, replan=True)
    assert metrics.replans == 1
    assert metrics.planned_length_m == length
    assert metrics.turns_after_smoothing == turns
    assert metrics.straight_moves == 3
    assert metrics.planning_time_ms == pytest.approx(6.0)
    assert metrics.expanded_cells == 17


def test_add_position_accumulates_distance():
    metrics = MissionMetrics()
    metrics.add_position(0.0, 0.0)
    metrics.add_position(3.0, 4.0)
    metrics.add_position(3.0, 5.0)
    assert metrics.actual_distance_m == pytest.approx(6.0)


def test_add_lidar_distance_keeps_minimum():
    metrics = MissionMetrics()
    metrics.add_lidar_distance(1.5)
    metrics.add_lidar_distance(0.8)
    metrics.add_lidar_distance(2.0)
    metrics.add_lidar_distance(None)
    assert metrics.min_lidar_distance_m == pytest.approx(0.8)


def test_point_errors_mean_and_max():
    metrics = MissionMetrics()
    metrics.add_point_error((0.0, 0.0), (0.0, 0.1))
    metrics.add_point_error((0.0, 0.0), (0.0, 0.3))
    assert metrics.mean_point_error_m == pytest.approx(0.2)
    assert metrics.max_point_error_m == pytest.approx(0.3)


def test_mission_time_and_success():
    metrics = MissionMetrics()
    metrics.start(10.0)
    metrics.finish(52.5, True)
    assert metrics.mission_time_s == pytest.approx(42.5)
    assert metrics.success is True


def test_finish_without_start_keeps_zero_time():
    metrics = MissionMetrics()
    metrics.finish(5.0, False)
    assert metrics.mission_time_s == 0.0
    assert metrics.success is False


def test_to_row_has_all_fields():
    metrics = MissionMetrics(experiment="T1")
    row = metrics.to_row()
    assert tuple(row.keys()) == CSV_FIELDS
    assert row["experiment"] == "T1"
    assert row["min_lidar_distance_m"] == ""
    assert row["success"] == 0


def test_to_row_rounds_values():
    metrics = MissionMetrics()
    metrics.add_lidar_distance(0.123456)
    metrics.finish(1.0, True)
    row = metrics.to_row()
    assert row["min_lidar_distance_m"] == 0.123
    assert row["success"] == 1


def test_write_and_append_csv(tmp_path):
    target = tmp_path / "result.csv"
    first = MissionMetrics(experiment="T1").to_row()
    second = MissionMetrics(experiment="T2").to_row()
    write_csv(target, [first])
    append_csv(target, second)
    with open(target, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["experiment"] for row in rows] == ["T1", "T2"]


def test_append_csv_creates_file_with_header(tmp_path):
    target = tmp_path / "new.csv"
    append_csv(target, MissionMetrics(experiment="T3").to_row())
    with open(target, newline="", encoding="utf-8") as handle:
        lines = handle.read().strip().splitlines()
    assert lines[0].split(",") == list(CSV_FIELDS)
    assert len(lines) == 2


def test_append_csv_creates_missing_folder(tmp_path):
    target = tmp_path / "results" / "runs.csv"
    append_csv(target, MissionMetrics(experiment="T4").to_row())
    assert target.exists()


def test_to_row_contains_parameter_columns():
    metrics = MissionMetrics(
        experiment="T5b",
        variant="B",
        smoothing="converge",
        base_speed=0.8,
        safe_distance=0.7,
        goal_tolerance=0.2,
    )
    row = metrics.to_row()
    assert row["base_speed_mps"] == 0.8
    assert row["safe_distance_m"] == 0.7
    assert row["goal_tolerance_m"] == 0.2
    assert row["variant"] == "B"
    assert row["smoothing"] == "converge"


def test_samples_use_time_since_start():
    metrics = MissionMetrics()
    metrics.start(10.0)
    metrics.add_sample(10.5, 1.0, 2.0, 0.81234)
    metrics.add_sample(11.0, 1.5, 2.5, None)
    assert metrics.samples == [(0.5, 1.0, 2.0, 0.812), (1.0, 1.5, 2.5, "")]


def test_write_trajectory_creates_file(tmp_path):
    results = tmp_path / "out" / "runs.csv"
    samples = [(0.0, 0.0, 0.0, 1.2), (0.5, 0.1, 0.0, "")]
    write_trajectory(results, "T9", samples)
    path = tmp_path / "out" / "trajectories" / "T9.csv"
    with open(path, encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert tuple(rows[0]) == TRAJECTORY_FIELDS
    assert rows[1] == ["0.0", "0.0", "0.0", "1.2"]
    assert rows[2] == ["0.5", "0.1", "0.0", ""]