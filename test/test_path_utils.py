import numpy as np
import pytest

from fpv_course.grid import OCCUPIED, GridMap
from fpv_course.path_utils import (
    SMOOTHING_MODES,
    count_turns,
    line_cells,
    line_of_sight,
    path_length,
    remove_collinear,
    smooth_once,
    smooth_path,
    segment_cost,
    smooth_until_converged,
)
from fpv_course.planner import VARIANTS, plan


def open_grid(height=12, width=12):
    return GridMap(np.zeros((height, width)), 0.05, 0.0, 0.0)


def grid_with(height, width, blocked):
    cells = np.zeros((height, width))
    for row, col in blocked:
        cells[row, col] = OCCUPIED
    return GridMap(cells, 0.05, 0.0, 0.0)


def test_remove_collinear_straight_line():
    path = [(0, 0), (0, 1), (0, 2), (0, 3)]
    assert remove_collinear(path) == [(0, 0), (0, 3)]


def test_remove_collinear_diagonal_line():
    path = [(0, 0), (1, 1), (2, 2), (3, 3)]
    assert remove_collinear(path) == [(0, 0), (3, 3)]


def test_remove_collinear_keeps_corners():
    path = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2)]
    assert remove_collinear(path) == [(0, 0), (0, 2), (2, 2)]


def test_remove_collinear_short_paths_unchanged():
    assert remove_collinear([]) == []
    assert remove_collinear([(1, 1)]) == [(1, 1)]
    assert remove_collinear([(1, 1), (2, 2)]) == [(1, 1), (2, 2)]


def test_remove_collinear_keeps_reversal():
    path = [(0, 0), (0, 2), (0, 1)]
    assert remove_collinear(path) == path


def test_remove_collinear_returns_new_list():
    path = [(0, 0), (0, 1)]
    assert remove_collinear(path) is not path


def test_line_cells_horizontal():
    assert line_cells((2, 0), (2, 3)) == [(2, 0), (2, 1), (2, 2), (2, 3)]


def test_line_cells_diagonal():
    assert line_cells((0, 0), (3, 3)) == [(0, 0), (1, 1), (2, 2), (3, 3)]


def test_line_cells_single_cell():
    assert line_cells((4, 4), (4, 4)) == [(4, 4)]


def test_line_cells_reverse_covers_same_endpoints():
    cells = line_cells((5, 1), (0, 6))
    assert cells[0] == (5, 1)
    assert cells[-1] == (0, 6)


def test_line_cells_steps_are_adjacent():
    for goal in [(7, 2), (2, 9), (-4, 5), (-3, -8)]:
        cells = line_cells((0, 0), goal)
        for (row_a, col_a), (row_b, col_b) in zip(cells, cells[1:]):
            assert max(abs(row_a - row_b), abs(col_a - col_b)) == 1


def test_line_of_sight_clear():
    assert line_of_sight(open_grid(), (0, 0), (10, 7))


def test_line_of_sight_blocked_by_obstacle():
    grid = grid_with(12, 12, [(5, 5)])
    assert not line_of_sight(grid, (0, 0), (10, 10))


def test_line_of_sight_blocked_by_diagonal_corner():
    grid = grid_with(4, 4, [(0, 1)])
    assert not line_of_sight(grid, (0, 0), (1, 1))


def test_line_of_sight_out_of_bounds():
    assert not line_of_sight(open_grid(5, 5), (0, 0), (0, 9))


def test_smooth_once_shortcuts_staircase_in_open_space():
    path = [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (2, 3), (3, 3)]
    result = smooth_once(open_grid(), path)
    assert result[0] == (0, 0)
    assert result[-1] == (3, 3)
    assert len(result) == 2


def test_smooth_once_keeps_corner_around_wall():
    blocked = [(row, 3) for row in range(0, 5)]
    grid = grid_with(8, 8, blocked)
    path = [(0, 0), (1, 1), (2, 2), (3, 2), (4, 2), (5, 2), (5, 3), (5, 4), (4, 4), (3, 5)]
    assert len(path) > 3
    result = smooth_once(grid, path)
    assert result[0] == path[0]
    assert result[-1] == path[-1]
    assert (5, 2) in result or (5, 3) in result or (5, 4) in result
    for cell_a, cell_b in zip(result, result[1:]):
        assert line_of_sight(grid, cell_a, cell_b)


def test_smooth_once_short_path_unchanged():
    path = [(0, 0), (1, 1)]
    assert smooth_once(open_grid(), path) == path


def test_smooth_until_converged_is_stable():
    grid = grid_with(15, 15, [(7, col) for col in range(0, 10)])
    result = plan(grid, (0, 0), (14, 0), VARIANTS["B"])
    assert result.found
    first = smooth_until_converged(grid, result.path)
    second = smooth_until_converged(grid, first)
    assert first == second


def test_smooth_path_none_returns_copy():
    path = [(0, 0), (0, 1), (0, 2)]
    result = smooth_path(open_grid(), path, "none")
    assert result == path
    assert result is not path


def test_smooth_path_collinear_mode():
    path = [(0, 0), (0, 1), (0, 2), (1, 3)]
    assert smooth_path(open_grid(), path, "collinear") == [(0, 0), (0, 2), (1, 3)]


def test_smooth_path_rejects_unknown_mode():
    with pytest.raises(ValueError):
        smooth_path(open_grid(), [(0, 0), (0, 1)], "fast")


def test_smooth_path_modes_keep_endpoints_and_visibility():
    rng = np.random.default_rng(21)
    cells = np.where(rng.random((25, 25)) < 0.15, OCCUPIED, 0)
    cells[0, 0] = 0
    cells[24, 24] = 0
    grid = GridMap(cells, 0.05, 0.0, 0.0)
    result = plan(grid, (0, 0), (24, 24), VARIANTS["B"])
    if not result.found:
        pytest.skip("random map has no path")
    for mode in SMOOTHING_MODES:
        smoothed = smooth_path(grid, result.path, mode)
        assert smoothed[0] == result.path[0]
        assert smoothed[-1] == result.path[-1]
        if mode != "none":
            for cell_a, cell_b in zip(smoothed, smoothed[1:]):
                assert line_of_sight(grid, cell_a, cell_b)


def test_smoothing_never_increases_length():
    rng = np.random.default_rng(8)
    cells = np.where(rng.random((25, 25)) < 0.15, OCCUPIED, 0)
    cells[0, 0] = 0
    cells[24, 24] = 0
    grid = GridMap(cells, 0.05, 0.0, 0.0)
    result = plan(grid, (0, 0), (24, 24), VARIANTS["B"])
    if not result.found:
        pytest.skip("random map has no path")
    base = path_length(result.path)
    for mode in ("collinear", "once", "converge"):
        assert path_length(smooth_path(grid, result.path, mode)) <= base + 1e-9


def test_path_length_straight_and_diagonal():
    assert path_length([(0, 0), (0, 4)]) == pytest.approx(4.0)
    assert path_length([(0, 0), (3, 4)]) == pytest.approx(5.0)
    assert path_length([(0, 0), (0, 4)], 0.05) == pytest.approx(0.2)


def test_path_length_empty_and_single():
    assert path_length([]) == 0.0
    assert path_length([(1, 1)]) == 0.0


def test_count_turns_straight_has_none():
    assert count_turns([(0, 0), (0, 1), (0, 2), (0, 3)]) == 0


def test_count_turns_l_shape():
    assert count_turns([(0, 0), (0, 1), (0, 2), (1, 2), (2, 2)]) == 1


def test_count_turns_staircase():
    path = [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2)]
    assert count_turns(path) == 3


def test_count_turns_short_paths():
    assert count_turns([]) == 0
    assert count_turns([(0, 0)]) == 0
    assert count_turns([(0, 0), (1, 1)]) == 0


def test_count_turns_after_smoothing_is_not_larger():
    path = [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (2, 3), (3, 3)]
    smoothed = smooth_path(open_grid(), path, "converge")
    assert count_turns(smoothed) <= count_turns(path)


def expensive_band_costs(height=12, width=12):
    costs = np.ones((height, width))
    costs[4:8, 3:9] = 10.0
    return costs


def test_segment_cost_without_extra_cost_is_length():
    costs = np.ones((10, 10)).tolist()
    assert segment_cost(costs, (0, 0), (0, 5)) == pytest.approx(5.0)
    assert segment_cost(costs, (0, 0), (3, 3)) == pytest.approx(3 * 2 ** 0.5)


def test_segment_cost_counts_cell_multipliers():
    costs = np.ones((1, 6))
    costs[0, 3] = 4.0
    assert segment_cost(costs.tolist(), (0, 0), (0, 5)) == pytest.approx(8.0)


def test_cost_map_of_ones_gives_same_smoothing():
    grid = grid_with(15, 15, [(7, col) for col in range(0, 10)])
    result = plan(grid, (0, 0), (14, 0), VARIANTS["B"])
    plain = smooth_path(grid, result.path, "converge")
    weighted = smooth_path(grid, result.path, "converge", np.ones((15, 15)))
    assert weighted == plain


def test_smoothing_does_not_shortcut_through_expensive_cells():
    grid = open_grid(12, 12)
    costs = expensive_band_costs()
    result = plan(grid, (6, 0), (6, 11), VARIANTS["B"], costs)
    smoothed = smooth_path(grid, result.path, "converge", costs)
    for cell_a, cell_b in zip(smoothed, smoothed[1:]):
        assert segment_cost(costs.tolist(), cell_a, cell_b) < 40.0
    straight = segment_cost(costs.tolist(), (6, 0), (6, 11))
    chosen = sum(
        segment_cost(costs.tolist(), a, b) for a, b in zip(smoothed, smoothed[1:])
    )
    assert chosen < straight


def test_smoothing_with_costs_never_increases_cost():
    rng = np.random.default_rng(17)
    cells = np.where(rng.random((25, 25)) < 0.12, OCCUPIED, 0)
    cells[0, 0] = 0
    cells[24, 24] = 0
    grid = GridMap(cells, 0.05, 0.0, 0.0)
    costs = 1.0 + 4.0 * (rng.random((25, 25)) < 0.3)
    result = plan(grid, (0, 0), (24, 24), VARIANTS["B"], costs)
    if not result.found:
        pytest.skip("random map has no path")
    lists = costs.tolist()
    base = sum(segment_cost(lists, a, b) for a, b in zip(result.path, result.path[1:]))
    for mode in ("collinear", "once", "converge"):
        smoothed = smooth_path(grid, result.path, mode, costs)
        total = sum(segment_cost(lists, a, b) for a, b in zip(smoothed, smoothed[1:]))
        assert total <= base + 1e-6