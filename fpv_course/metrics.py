import csv
import math
import os
from dataclasses import dataclass, field

from .path_utils import count_turns, path_length

CSV_FIELDS = (
    "experiment",
    "variant",
    "smoothing",
    "base_speed_mps",
    "safe_distance_m",
    "goal_tolerance_m",
    "planned_length_m",
    "actual_distance_m",
    "planning_time_ms",
    "expanded_cells",
    "replans",
    "straight_moves",
    "diagonal_moves",
    "turns_after_smoothing",
    "mission_time_s",
    "min_lidar_distance_m",
    "mean_point_error_m",
    "max_point_error_m",
    "success",
)


TRAJECTORY_FIELDS = ("time_s", "x_m", "y_m", "lidar_min_m")


def point_error(target, actual):
    return math.hypot(target[0] - actual[0], target[1] - actual[1])


@dataclass
class MissionMetrics:
    experiment: str = ""
    variant: str = ""
    smoothing: str = ""
    base_speed: float = 0.0
    safe_distance: float = 0.0
    goal_tolerance: float = 0.0
    planned_length_m: float = 0.0
    actual_distance_m: float = 0.0
    planning_time_ms: float = 0.0
    expanded_cells: int = 0
    replans: int = 0
    straight_moves: int = 0
    diagonal_moves: int = 0
    turns_after_smoothing: int = 0
    mission_time_s: float = 0.0
    min_lidar_distance_m: float = math.inf
    point_errors: list = field(default_factory=list)
    samples: list = field(default_factory=list)
    success: bool = False
    last_position: tuple = None
    started_at: float = None

    def start(self, now):
        self.started_at = now

    def finish(self, now, success):
        if self.started_at is not None:
            self.mission_time_s = now - self.started_at
        self.success = bool(success)

    def add_plan(self, result, smoothed_path, resolution, replan=False):
        self.planning_time_ms += result.planning_time_ms
        self.expanded_cells += result.expanded

        if replan:
            self.replans += 1
            return

        self.planned_length_m += path_length(smoothed_path, resolution)
        self.turns_after_smoothing += count_turns(smoothed_path)
        self.straight_moves += result.straight_moves
        self.diagonal_moves += result.diagonal_moves

    def add_position(self, x, y):
        if self.last_position is not None:
            self.actual_distance_m += math.hypot(
                x - self.last_position[0], y - self.last_position[1]
            )
        self.last_position = (x, y)

    def add_sample(self, now, x, y, distance):
        started = self.started_at if self.started_at is not None else now
        lidar = "" if distance is None else round(distance, 3)
        self.samples.append(
            (round(now - started, 3), round(x, 3), round(y, 3), lidar)
        )

    def add_lidar_distance(self, distance):
        if distance is not None and distance < self.min_lidar_distance_m:
            self.min_lidar_distance_m = distance

    def add_point_error(self, target, actual):
        self.point_errors.append(point_error(target, actual))

    @property
    def mean_point_error_m(self):
        if not self.point_errors:
            return 0.0
        return sum(self.point_errors) / len(self.point_errors)

    @property
    def max_point_error_m(self):
        return max(self.point_errors, default=0.0)

    def to_row(self):
        min_distance = self.min_lidar_distance_m
        if math.isinf(min_distance):
            min_distance = ""
        else:
            min_distance = round(min_distance, 3)

        return {
            "experiment": self.experiment,
            "variant": self.variant,
            "smoothing": self.smoothing,
            "base_speed_mps": self.base_speed,
            "safe_distance_m": self.safe_distance,
            "goal_tolerance_m": self.goal_tolerance,
            "planned_length_m": round(self.planned_length_m, 3),
            "actual_distance_m": round(self.actual_distance_m, 3),
            "planning_time_ms": round(self.planning_time_ms, 3),
            "expanded_cells": self.expanded_cells,
            "replans": self.replans,
            "straight_moves": self.straight_moves,
            "diagonal_moves": self.diagonal_moves,
            "turns_after_smoothing": self.turns_after_smoothing,
            "mission_time_s": round(self.mission_time_s, 3),
            "min_lidar_distance_m": min_distance,
            "mean_point_error_m": round(self.mean_point_error_m, 3),
            "max_point_error_m": round(self.max_point_error_m, 3),
            "success": int(self.success),
        }


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def append_csv(path, row):
    folder = os.path.dirname(os.fspath(path))
    if folder:
        os.makedirs(folder, exist_ok=True)

    try:
        with open(path, "r", encoding="utf-8"):
            exists = True
    except FileNotFoundError:
        exists = False

    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def write_trajectory(results_csv, experiment, samples):
    folder = os.path.join(os.path.dirname(os.fspath(results_csv)), "trajectories")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{experiment}.csv")

    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(TRAJECTORY_FIELDS)
        writer.writerows(samples)