import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SafetyConfig:
    critical_distance: float = 0.6
    slow_radius: float = 0.8
    min_speed: float = 0.1
    lidar_range_min: float = 0.5
    lidar_range_max: float = 10.0

    def __post_init__(self):
        if self.critical_distance <= self.lidar_range_min:
            raise ValueError("critical_distance must exceed lidar_range_min")
        if self.slow_radius <= 0.0:
            raise ValueError("slow_radius must be positive")
        if self.min_speed < 0.0:
            raise ValueError("min_speed must not be negative")


def valid_ranges(ranges, range_min, range_max):
    return [
        value
        for value in ranges
        if math.isfinite(value) and range_min <= value <= range_max
    ]


def min_scan_distance(ranges, range_min, range_max):
    values = valid_ranges(ranges, range_min, range_max)
    if not values:
        return None
    return min(values)


def sector_min_distance(
    ranges, angle_min, angle_increment, center, half_width, range_min, range_max
):
    selected = []

    for index, value in enumerate(ranges):
        angle = angle_min + index * angle_increment
        difference = math.atan2(
            math.sin(angle - center), math.cos(angle - center)
        )
        if abs(difference) <= half_width:
            selected.append(value)

    return min_scan_distance(selected, range_min, range_max)


def is_critical(distance, config):
    return distance is not None and distance < config.critical_distance


def path_is_clear(grid, path_cells):
    return all(grid.is_free(row, col) for row, col in path_cells)


def first_blocked_index(grid, path_cells):
    for index, (row, col) in enumerate(path_cells):
        if not grid.is_free(row, col):
            return index
    return None


def follow_speed(distance_to_goal, base_speed, config):
    if distance_to_goal <= 0.0:
        return 0.0

    if distance_to_goal >= config.slow_radius:
        return base_speed

    scaled = base_speed * distance_to_goal / config.slow_radius
    return min(base_speed, max(config.min_speed, scaled))