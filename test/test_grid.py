import math

import numpy as np
import pytest

from fpv_course.grid import FREE, OCCUPIED, UNKNOWN, GridMap, dilate


def make_grid(rows, resolution=0.05, origin_x=0.0, origin_y=0.0):
    return GridMap(np.array(rows), resolution, origin_x, origin_y)


def test_world_to_cell_uses_floor_with_origin():
    grid = GridMap(np.zeros((157, 217)), 0.05, -0.92, -0.93)
    assert grid.world_to_cell(0.0, 0.0) == (18, 18)


def test_world_to_cell_negative_coordinates_floor():
    grid = GridMap(np.zeros((10, 10)), 0.05, 0.0, 0.0)
    assert grid.world_to_cell(-0.01, -0.01) == (-1, -1)


def test_cell_to_world_returns_cell_center():
    grid = GridMap(np.zeros((10, 10)), 0.1, 1.0, 2.0)
    x, y = grid.cell_to_world(3, 4)
    assert x == pytest.approx(1.45)
    assert y == pytest.approx(2.35)


def test_round_trip_cell_world_cell():
    grid = GridMap(np.zeros((40, 50)), 0.05, -0.92, -0.93)
    for row, col in [(0, 0), (10, 20), (39, 49)]:
        x, y = grid.cell_to_world(row, col)
        assert grid.world_to_cell(x, y) == (row, col)


def test_cells_to_world_converts_every_cell():
    grid = GridMap(np.zeros((5, 5)), 1.0, 0.0, 0.0)
    assert grid.cells_to_world([(0, 0), (1, 2)]) == [(0.5, 0.5), (2.5, 1.5)]


def test_from_flat_is_row_major():
    grid = GridMap.from_flat([0, 1, 2, 3, 4, 5], 3, 2, 0.05, 0.0, 0.0)
    assert grid.cells.shape == (2, 3)
    assert grid.cells[0, 2] == 2
    assert grid.cells[1, 0] == 3


def test_from_flat_rejects_wrong_length():
    with pytest.raises(ValueError):
        GridMap.from_flat([0, 1, 2], 2, 2, 0.05, 0.0, 0.0)


def test_rejects_non_positive_resolution():
    with pytest.raises(ValueError):
        GridMap(np.zeros((2, 2)), 0.0, 0.0, 0.0)


def test_rejects_non_two_dimensional_cells():
    with pytest.raises(ValueError):
        GridMap(np.zeros(4), 0.05, 0.0, 0.0)


def test_in_bounds_and_is_free():
    grid = make_grid([[0, 100], [-1, 0]])
    assert grid.in_bounds(1, 1)
    assert not grid.in_bounds(2, 0)
    assert not grid.in_bounds(-1, 0)
    assert grid.is_free(0, 0)
    assert not grid.is_free(0, 1)
    assert not grid.is_free(1, 0)
    assert not grid.is_free(5, 5)


def test_blocked_mask_treats_unknown_as_blocked_by_default():
    grid = make_grid([[0, 100, -1]])
    assert grid.blocked_mask().tolist() == [[False, True, True]]


def test_blocked_mask_can_allow_unknown():
    grid = make_grid([[0, 100, -1]])
    assert grid.blocked_mask(unknown_blocked=False).tolist() == [[False, True, False]]


def test_blocked_mask_threshold():
    grid = make_grid([[49, 50, 51]])
    assert grid.blocked_mask().tolist() == [[False, True, True]]


def test_dilate_radius_zero_returns_copy():
    mask = np.zeros((5, 5), dtype=bool)
    mask[2, 2] = True
    result = dilate(mask, 0)
    assert result.tolist() == mask.tolist()
    assert result is not mask


def test_dilate_radius_two_gives_thirteen_cells():
    mask = np.zeros((9, 9), dtype=bool)
    mask[4, 4] = True
    assert int(dilate(mask, 2).sum()) == 13


def test_dilate_radius_one_gives_plus_shape():
    mask = np.zeros((5, 5), dtype=bool)
    mask[2, 2] = True
    result = dilate(mask, 1)
    assert int(result.sum()) == 5
    assert result[1, 2] and result[3, 2] and result[2, 1] and result[2, 3]
    assert not result[1, 1]


def test_dilate_at_border_does_not_wrap():
    mask = np.zeros((5, 5), dtype=bool)
    mask[0, 0] = True
    result = dilate(mask, 2)
    assert not result[4, 4]
    assert not result[0, 4]
    assert result[0, 2] and result[2, 0]


def test_inflate_marks_cells_within_radius():
    cells = np.zeros((11, 11), dtype=np.int16)
    cells[5, 5] = OCCUPIED
    grid = GridMap(cells, 0.1, 0.0, 0.0)
    inflated = grid.inflate(0.2)
    assert not inflated.is_free(5, 7)
    assert not inflated.is_free(7, 5)
    assert inflated.is_free(5, 8)
    assert inflated.is_free(7, 7)


def test_inflate_does_not_modify_original():
    cells = np.zeros((7, 7), dtype=np.int16)
    cells[3, 3] = OCCUPIED
    grid = GridMap(cells, 0.1, 0.0, 0.0)
    grid.inflate(0.3)
    assert grid.cells.sum() == OCCUPIED


def test_inflate_rejects_negative_radius():
    grid = make_grid([[0]])
    with pytest.raises(ValueError):
        grid.inflate(-0.1)


def test_inflate_blocks_unknown_cells_by_default():
    grid = make_grid([[0, UNKNOWN, 0]])
    inflated = grid.inflate(0.0)
    assert inflated.cells.tolist() == [[FREE, OCCUPIED, FREE]]


def test_inflate_can_keep_unknown_free():
    grid = make_grid([[0, UNKNOWN, 0]])
    inflated = grid.inflate(0.0, unknown_blocked=False)
    assert inflated.cells.tolist() == [[FREE, FREE, FREE]]


def test_inflate_keeps_geometry():
    grid = GridMap(np.zeros((4, 6)), 0.05, -0.92, -0.93)
    inflated = grid.inflate(0.1)
    assert inflated.resolution == 0.05
    assert inflated.origin_x == -0.92
    assert inflated.origin_y == -0.93
    assert inflated.cells.shape == (4, 6)


def test_nearest_free_returns_same_cell_when_free():
    grid = make_grid([[0, 0], [0, 0]])
    assert grid.nearest_free(0, 0, 0.1) == (0, 0)


def test_nearest_free_finds_closest_free_cell():
    cells = np.full((7, 7), OCCUPIED, dtype=np.int16)
    cells[3, 6] = FREE
    cells[3, 0] = FREE
    grid = GridMap(cells, 1.0, 0.0, 0.0)
    assert grid.nearest_free(3, 4, 5.0) == (3, 6)


def test_nearest_free_returns_none_when_out_of_radius():
    cells = np.full((7, 7), OCCUPIED, dtype=np.int16)
    cells[0, 0] = FREE
    grid = GridMap(cells, 1.0, 0.0, 0.0)
    assert grid.nearest_free(6, 6, 2.0) is None


def test_nearest_free_respects_euclidean_radius():
    cells = np.full((9, 9), OCCUPIED, dtype=np.int16)
    cells[4 + 3, 4 + 3] = FREE
    grid = GridMap(cells, 1.0, 0.0, 0.0)
    assert grid.nearest_free(4, 4, 3.0) is None
    assert grid.nearest_free(4, 4, math.hypot(3, 3) + 0.1) == (7, 7)


class FakeInfo:
    def __init__(self, width, height, resolution, x, y):
        self.width = width
        self.height = height
        self.resolution = resolution
        self.origin = type(
            "Origin", (), {"position": type("Pos", (), {"x": x, "y": y})()}
        )()


class FakeOccupancy:
    def __init__(self, data, width, height, resolution, x, y):
        self.data = data
        self.info = FakeInfo(width, height, resolution, x, y)


def test_from_occupancy_reads_message_fields():
    message = FakeOccupancy([0, 100, -1, 0, 0, 0], 3, 2, 0.05, -1.0, -2.0)
    grid = GridMap.from_occupancy(message)
    assert grid.cells.shape == (2, 3)
    assert grid.cells[0, 1] == 100
    assert grid.cells[0, 2] == UNKNOWN
    assert grid.resolution == 0.05
    assert grid.origin_x == -1.0
    assert grid.origin_y == -2.0


def test_extended_to_returns_same_grid_when_points_inside():
    grid = GridMap(np.zeros((10, 10)), 0.1, 0.0, 0.0)
    assert grid.extended_to([(0.5, 0.5)]) is grid


def test_extended_to_adds_unknown_cells_and_keeps_world_alignment():
    cells = np.zeros((10, 10), dtype=np.int16)
    cells[2, 3] = OCCUPIED
    grid = GridMap(cells, 0.1, 0.0, 0.0)
    extended = grid.extended_to([(-0.5, -0.3), (1.5, 1.4)])
    assert extended.origin_x == pytest.approx(-0.5)
    assert extended.origin_y == pytest.approx(-0.3)
    assert extended.width == 21
    assert extended.height == 18
    row, col = extended.world_to_cell(0.35, 0.25)
    assert extended.cells[row, col] == OCCUPIED
    assert extended.cells[0, 0] == UNKNOWN
    assert extended.cells[-1, -1] == UNKNOWN


def test_extended_to_covers_points_with_margin():
    grid = GridMap(np.zeros((10, 10)), 0.1, 0.0, 0.0)
    extended = grid.extended_to([(3.0, 0.5)], margin=0.2)
    row, col = extended.world_to_cell(3.2, 0.5)
    assert extended.in_bounds(row, col)


def test_extended_to_keeps_original_when_extended_on_one_side():
    grid = GridMap(np.zeros((4, 4)), 0.5, 1.0, 1.0)
    extended = grid.extended_to([(4.0, 1.0)])
    assert extended.origin_x == 1.0
    assert extended.height == 4
    assert extended.width > 4


def test_unknown_mask_marks_only_unknown_cells():
    grid = make_grid([[0, UNKNOWN, 100, UNKNOWN]])
    assert grid.unknown_mask().tolist() == [[False, True, False, True]]