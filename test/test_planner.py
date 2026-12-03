import math

import numpy as np
import pytest

from fpv_course.grid import OCCUPIED, GridMap
from fpv_course.planner import (
    DIAGONAL_COST,
    HEURISTICS,
    STATUS_GOAL_BLOCKED,
    STATUS_NO_PATH,
    STATUS_OK,
    STATUS_START_BLOCKED,
    VARIANTS,
    PlannerConfig,
    count_moves,
    plan,
)


def open_grid(height=10, width=10):
    return GridMap(np.zeros((height, width)), 0.05, 0.0, 0.0)


def grid_from(rows):
    return GridMap(np.array(rows), 0.05, 0.0, 0.0)


def path_is_valid(grid, path):
    for (row_a, col_a), (row_b, col_b) in zip(path, path[1:]):
        if max(abs(row_a - row_b), abs(col_a - col_b)) != 1:
            return False
        if not grid.is_free(row_b, col_b):
            return False
        if row_a != row_b and col_a != col_b:
            if not grid.is_free(row_b, col_a) or not grid.is_free(row_a, col_b):
                return False
    return True


def test_straight_path_variant_b():
    result = plan(open_grid(), (0, 0), (0, 6), VARIANTS["B"])
    assert result.status == STATUS_OK
    assert result.found
    assert result.cost == pytest.approx(6.0)
    assert result.path[0] == (0, 0)
    assert result.path[-1] == (0, 6)
    assert result.straight_moves == 6
    assert result.diagonal_moves == 0


def test_diagonal_path_variant_b_uses_diagonals():
    result = plan(open_grid(), (0, 0), (3, 3), VARIANTS["B"])
    assert result.cost == pytest.approx(3 * DIAGONAL_COST)
    assert result.diagonal_moves == 3
    assert result.straight_moves == 0


def test_diagonal_path_variant_a_is_manhattan():
    result = plan(open_grid(), (0, 0), (3, 3), VARIANTS["A"])
    assert result.cost == pytest.approx(6.0)
    assert result.diagonal_moves == 0
    assert result.straight_moves == 6


def test_start_equals_goal():
    result = plan(open_grid(), (2, 2), (2, 2), VARIANTS["B"])
    assert result.status == STATUS_OK
    assert result.path == [(2, 2)]
    assert result.cost == 0.0


def test_start_blocked():
    grid = grid_from([[OCCUPIED, 0], [0, 0]])
    result = plan(grid, (0, 0), (1, 1), VARIANTS["B"])
    assert result.status == STATUS_START_BLOCKED
    assert not result.found
    assert result.path == []


def test_start_out_of_bounds_is_blocked():
    result = plan(open_grid(), (-1, 0), (1, 1), VARIANTS["B"])
    assert result.status == STATUS_START_BLOCKED


def test_goal_blocked():
    grid = grid_from([[0, 0], [0, OCCUPIED]])
    result = plan(grid, (0, 0), (1, 1), VARIANTS["B"])
    assert result.status == STATUS_GOAL_BLOCKED


def test_goal_out_of_bounds_is_blocked():
    result = plan(open_grid(), (0, 0), (50, 50), VARIANTS["B"])
    assert result.status == STATUS_GOAL_BLOCKED


def test_no_path_when_wall_separates():
    grid = grid_from(
        [
            [0, 0, OCCUPIED, 0, 0],
            [0, 0, OCCUPIED, 0, 0],
            [0, 0, OCCUPIED, 0, 0],
        ]
    )
    result = plan(grid, (0, 0), (0, 4), VARIANTS["B"])
    assert result.status == STATUS_NO_PATH
    assert result.expanded > 0
    assert result.path == []


def test_path_goes_through_gap():
    grid = grid_from(
        [
            [0, 0, OCCUPIED, 0, 0],
            [0, 0, OCCUPIED, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    result = plan(grid, (0, 0), (0, 4), VARIANTS["B"])
    assert result.found
    assert (2, 2) in result.path
    assert path_is_valid(grid, result.path)


def test_diagonal_through_corner_is_forbidden():
    grid = grid_from([[0, OCCUPIED], [OCCUPIED, 0]])
    result = plan(grid, (0, 0), (1, 1), VARIANTS["B"])
    assert result.status == STATUS_NO_PATH


def test_diagonal_next_to_single_obstacle_is_forbidden():
    grid = grid_from([[0, OCCUPIED], [0, 0]])
    result = plan(grid, (0, 0), (1, 1), VARIANTS["B"])
    assert result.found
    assert result.diagonal_moves == 0
    assert result.path == [(0, 0), (1, 0), (1, 1)]


def test_unit_resolution_does_not_change_cell_costs():
    grid = GridMap(np.zeros((5, 5)), 0.5, 0.0, 0.0)
    result = plan(grid, (0, 0), (0, 4), VARIANTS["B"])
    assert result.cost == pytest.approx(4.0)


def test_variant_a_never_cheaper_than_b():
    rng = np.random.default_rng(7)
    for _ in range(10):
        cells = np.where(rng.random((15, 15)) < 0.2, OCCUPIED, 0)
        cells[0, 0] = 0
        cells[14, 14] = 0
        grid = GridMap(cells, 0.05, 0.0, 0.0)
        a = plan(grid, (0, 0), (14, 14), VARIANTS["A"])
        b = plan(grid, (0, 0), (14, 14), VARIANTS["B"])
        assert a.found == b.found
        if a.found:
            assert a.cost >= b.cost - 1e-9


def test_dijkstra_matches_astar_cost():
    rng = np.random.default_rng(11)
    for _ in range(10):
        cells = np.where(rng.random((15, 15)) < 0.25, OCCUPIED, 0)
        cells[0, 0] = 0
        cells[14, 14] = 0
        grid = GridMap(cells, 0.05, 0.0, 0.0)
        b = plan(grid, (0, 0), (14, 14), VARIANTS["B"])
        d = plan(grid, (0, 0), (14, 14), VARIANTS["D"])
        assert b.found == d.found
        if b.found:
            assert d.cost == pytest.approx(b.cost)


def test_dijkstra_expands_more_than_astar():
    grid = open_grid(30, 30)
    b = plan(grid, (0, 0), (29, 29), VARIANTS["B"])
    d = plan(grid, (0, 0), (29, 29), VARIANTS["D"])
    assert d.expanded > b.expanded


def test_weighted_variant_finds_valid_path():
    rng = np.random.default_rng(3)
    cells = np.where(rng.random((20, 20)) < 0.2, OCCUPIED, 0)
    cells[0, 0] = 0
    cells[19, 19] = 0
    grid = GridMap(cells, 0.05, 0.0, 0.0)
    b = plan(grid, (0, 0), (19, 19), VARIANTS["B"])
    c = plan(grid, (0, 0), (19, 19), VARIANTS["C"])
    assert b.found == c.found
    if c.found:
        assert path_is_valid(grid, c.path)
        assert c.cost >= b.cost - 1e-9


def test_paths_are_valid_on_random_maps():
    rng = np.random.default_rng(5)
    for name in ("A", "B", "C", "D"):
        cells = np.where(rng.random((20, 20)) < 0.2, OCCUPIED, 0)
        cells[0, 0] = 0
        cells[19, 19] = 0
        grid = GridMap(cells, 0.05, 0.0, 0.0)
        result = plan(grid, (0, 0), (19, 19), VARIANTS[name])
        if result.found:
            assert path_is_valid(grid, result.path)


def test_cost_equals_sum_of_moves():
    grid = open_grid(12, 12)
    result = plan(grid, (0, 0), (5, 11), VARIANTS["B"])
    expected = result.straight_moves + result.diagonal_moves * DIAGONAL_COST
    assert result.cost == pytest.approx(expected)
    assert result.straight_moves + result.diagonal_moves == len(result.path) - 1


def test_planning_time_is_recorded():
    result = plan(open_grid(), (0, 0), (5, 5), VARIANTS["B"])
    assert result.planning_time_ms >= 0.0


def test_count_moves():
    path = [(0, 0), (0, 1), (1, 2), (2, 2)]
    assert count_moves(path) == (2, 1)


def test_count_moves_empty_and_single():
    assert count_moves([]) == (0, 0)
    assert count_moves([(1, 1)]) == (0, 0)


def test_heuristics_values():
    assert HEURISTICS["manhattan"](3, 4) == 7.0
    assert HEURISTICS["euclidean"](3, 4) == pytest.approx(5.0)
    assert HEURISTICS["zero"](3, 4) == 0.0
    assert HEURISTICS["diagonal"](3, 3) == pytest.approx(3 * DIAGONAL_COST)
    assert HEURISTICS["diagonal"](0, 5) == pytest.approx(5.0)
    assert HEURISTICS["diagonal"](2, 5) == pytest.approx(
        3 + 2 * DIAGONAL_COST
    )


def test_config_validation():
    with pytest.raises(ValueError):
        PlannerConfig(neighbors=6)
    with pytest.raises(ValueError):
        PlannerConfig(heuristic="unknown")
    with pytest.raises(ValueError):
        PlannerConfig(weight=-1.0)


def test_config_defaults_are_variant_b():
    assert PlannerConfig() == VARIANTS["B"]


def test_variants_table():
    assert VARIANTS["A"].neighbors == 4
    assert VARIANTS["A"].heuristic == "manhattan"
    assert VARIANTS["B"].neighbors == 8
    assert VARIANTS["B"].heuristic == "diagonal"
    assert VARIANTS["B"].weight == 1.0
    assert VARIANTS["C"].weight == 1.5
    assert VARIANTS["D"].weight == 0.0
    assert VARIANTS["D"].heuristic == "zero"


def test_diagonal_cost_value():
    assert DIAGONAL_COST == pytest.approx(math.sqrt(2.0))


def test_cost_map_of_ones_changes_nothing():
    grid = open_grid(8, 8)
    plain = plan(grid, (0, 0), (7, 7), VARIANTS["B"])
    weighted = plan(grid, (0, 0), (7, 7), VARIANTS["B"], np.ones((8, 8)))
    assert weighted.cost == pytest.approx(plain.cost)
    assert weighted.path == plain.path


def test_cost_map_multiplies_step_cost():
    grid = open_grid(3, 6)
    result = plan(grid, (1, 0), (1, 4), VARIANTS["B"], np.full((3, 6), 2.0))
    assert result.cost == pytest.approx(8.0)


def test_cost_map_makes_path_avoid_expensive_region():
    grid = open_grid(7, 11)
    cost_map = np.ones((7, 11))
    cost_map[2:5, 4:7] = 20.0
    result = plan(grid, (3, 0), (3, 10), VARIANTS["B"], cost_map)
    assert result.found
    for row, col in result.path:
        assert not (2 <= row < 5 and 4 <= col < 7)


def test_cost_map_without_detour_is_still_crossed():
    grid = grid_from([[0, 0, 0, 0, 0]])
    cost_map = np.array([[1.0, 1.0, 5.0, 1.0, 1.0]])
    result = plan(grid, (0, 0), (0, 4), VARIANTS["B"], cost_map)
    assert result.found
    assert result.cost == pytest.approx(1 + 5 + 1 + 1)


def test_cost_map_shape_mismatch_is_rejected():
    with pytest.raises(ValueError):
        plan(open_grid(4, 4), (0, 0), (3, 3), VARIANTS["B"], np.ones((3, 3)))


def test_cost_map_below_one_is_rejected():
    cost_map = np.ones((4, 4))
    cost_map[1, 1] = 0.5
    with pytest.raises(ValueError):
        plan(open_grid(4, 4), (0, 0), (3, 3), VARIANTS["B"], cost_map)


def test_dijkstra_matches_astar_with_cost_map():
    rng = np.random.default_rng(13)
    for _ in range(6):
        cells = np.where(rng.random((15, 15)) < 0.15, OCCUPIED, 0)
        cells[0, 0] = 0
        cells[14, 14] = 0
        grid = GridMap(cells, 0.05, 0.0, 0.0)
        cost_map = 1.0 + 3.0 * rng.random((15, 15))
        b = plan(grid, (0, 0), (14, 14), VARIANTS["B"], cost_map)
        d = plan(grid, (0, 0), (14, 14), VARIANTS["D"], cost_map)
        assert b.found == d.found
        if b.found:
            assert d.cost == pytest.approx(b.cost)