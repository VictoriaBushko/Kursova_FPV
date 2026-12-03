import math

import numpy as np
import pytest

from fpv_course.grid import OCCUPIED, GridMap
from fpv_course.safety import (
    SafetyConfig,
    first_blocked_index,
    follow_speed,
    is_critical,
    min_scan_distance,
    path_is_clear,
    sector_min_distance,
    valid_ranges,
)


def test_config_rejects_critical_distance_inside_blind_zone():
    with pytest.raises(ValueError):
        SafetyConfig(critical_distance=0.5, lidar_range_min=0.5)
    with pytest.raises(ValueError):
        SafetyConfig(critical_distance=0.3)


def test_config_rejects_bad_slow_radius_and_min_speed():
    with pytest.raises(ValueError):
        SafetyConfig(slow_radius=0.0)
    with pytest.raises(ValueError):
        SafetyConfig(min_speed=-0.1)


def test_valid_ranges_filters_invalid_values():
    values = [math.inf, math.nan, 0.2, 0.5, 3.0, 10.0, 12.0]
    assert valid_ranges(values, 0.5, 10.0) == [0.5, 3.0, 10.0]


def test_min_scan_distance():
    assert min_scan_distance([3.0, 1.2, math.inf, 0.1], 0.5, 10.0) == 1.2


def test_min_scan_distance_without_valid_values():
    assert min_scan_distance([math.inf, math.nan], 0.5, 10.0) is None
    assert min_scan_distance([], 0.5, 10.0) is None


def test_sector_min_distance_selects_front_sector():
    increment = math.pi / 2
    ranges = [5.0, 1.0, 5.0, 0.8]
    front = sector_min_distance(
        ranges, 0.0, increment, 0.0, 0.1, 0.5, 10.0
    )
    left = sector_min_distance(
        ranges, 0.0, increment, math.pi / 2, 0.1, 0.5, 10.0
    )
    assert front == 5.0
    assert left == 1.0


def test_sector_min_distance_wraps_angles():
    increment = math.pi / 2
    ranges = [5.0, 1.0, 5.0, 0.8]
    behind = sector_min_distance(
        ranges, 0.0, increment, -math.pi / 2, 0.1, 0.5, 10.0
    )
    assert behind == 0.8


def test_sector_min_distance_empty_sector():
    result = sector_min_distance(
        [1.0, 2.0], 0.0, 1.0, 3.0, 0.1, 0.5, 10.0
    )
    assert result is None


def test_is_critical():
    config = SafetyConfig()
    assert is_critical(0.55, config)
    assert not is_critical(0.6, config)
    assert not is_critical(2.0, config)
    assert not is_critical(None, config)


def make_grid():
    cells = np.zeros((5, 5))
    cells[2, 2] = OCCUPIED
    return GridMap(cells, 0.05, 0.0, 0.0)


def test_path_is_clear_and_blocked():
    grid = make_grid()
    assert path_is_clear(grid, [(0, 0), (0, 1), (0, 2)])
    assert not path_is_clear(grid, [(2, 0), (2, 1), (2, 2)])


def test_path_is_clear_out_of_bounds():
    assert not path_is_clear(make_grid(), [(0, 0), (0, 9)])


def test_first_blocked_index():
    grid = make_grid()
    assert first_blocked_index(grid, [(2, 0), (2, 1), (2, 2), (2, 3)]) == 2
    assert first_blocked_index(grid, [(0, 0), (0, 1)]) is None


def test_follow_speed_full_speed_far_from_goal():
    config = SafetyConfig()
    assert follow_speed(5.0, 0.6, config) == 0.6
    assert follow_speed(config.slow_radius, 0.6, config) == 0.6


def test_follow_speed_slows_near_goal():
    config = SafetyConfig(slow_radius=1.0, min_speed=0.1)
    assert follow_speed(0.5, 0.6, config) == pytest.approx(0.3)


def test_follow_speed_has_minimum_before_goal():
    config = SafetyConfig(slow_radius=1.0, min_speed=0.1)
    assert follow_speed(0.05, 0.6, config) == pytest.approx(0.1)


def test_follow_speed_zero_at_goal():
    config = SafetyConfig()
    assert follow_speed(0.0, 0.6, config) == 0.0
    assert follow_speed(-0.1, 0.6, config) == 0.0


def test_follow_speed_never_exceeds_base_speed():
    config = SafetyConfig(slow_radius=1.0, min_speed=0.5)
    for base in (0.4, 0.6, 0.8):
        for distance in (0.01, 0.2, 0.9, 3.0):
            assert follow_speed(distance, base, config) <= base + 1e-9