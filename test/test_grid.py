import math

import numpy as np
import pytest

from fpv_course.grid import FREE, OCCUPIED, UNKNOWN, GridMap, dilate


def make_grid(rows, resolution=0.05, origin_x=0.0, origin_y=0.0):
    return GridMap(np.array(rows), resolution, origin_x, origin_y)


def test_world_to_cell():
    grid = GridMap(np.zeros((157, 217)), 0.05, -0.92, -0.93)
    assert grid.world_to_cell(0.0, 0.0) == (18, 18)

    grid = GridMap(np.zeros((10, 10)), 0.05, 0.0, 0.0)
    assert grid.world_to_cell(-0.01, -0.01) == (-1, -1)


def test_cell_to_world():
    grid = GridMap(np.zeros((10, 10)), 0.1, 1.0, 2.0)
    x, y = grid.cell_to_world(3, 4)
    assert x == pytest.approx(1.45)
    assert y == pytest.approx(2.35)

    grid = GridMap(np.zeros((40, 50)), 0.05, -0.92, -0.93)
    for row, col in [(0, 0), (10, 20), (39, 49)]:
        x, y = grid.cell_to_world(row, col)
        assert grid.world_to_cell(x, y) == (row, col)

    grid = GridMap(np.zeros((5, 5)), 1.0, 0.0, 0.0)
    assert grid.cells_to_world([(0, 0), (1, 2)]) == [(0.5, 0.5), (2.5, 1.5)]


def test_construction():
    grid = GridMap.from_flat([0, 1, 2, 3, 4, 5], 3, 2, 0.05, 0.0, 0.0)
    assert grid.cells.shape == (2, 3)
    assert grid.cells[0, 2] == 2
    assert grid.cells[1, 0] == 3

    message = FakeOccupancy([0, 100, -1, 0, 0, 0], 3, 2, 0.05, -1.0, -2.0)
    grid = GridMap.from_occupancy(message)
    assert grid.cells.shape == (2, 3)
    assert grid.cells[0, 1] == 100
    assert grid.cells[0, 2] == UNKNOWN
    assert grid.resolution == 0.05
    assert grid.origin_x == -1.0
    assert grid.origin_y == -2.0


def test_construction_validation():
    with pytest.raises(ValueError):
        GridMap.from_flat([0, 1, 2], 2, 2, 0.05, 0.0, 0.0)

    with pytest.raises(ValueError):
        GridMap(np.zeros((2, 2)), 0.0, 0.0, 0.0)

    with pytest.raises(ValueError):
        GridMap(np.zeros(4), 0.05, 0.0, 0.0)


def test_bounds_and_unknown_mask():
    grid = make_grid([[0, 100], [-1, 0]])
    assert grid.in_bounds(1, 1)
    assert not grid.in_bounds(2, 0)
    assert not grid.in_bounds(-1, 0)
    assert grid.is_free(0, 0)
    assert not grid.is_free(0, 1)
    assert not grid.is_free(1, 0)
    assert not grid.is_free(5, 5)

    grid = make_grid([[0, UNKNOWN, 100, UNKNOWN]])
    assert grid.unknown_mask().tolist() == [[False, True, False, True]]


def test_blocked_mask():
    grid = make_grid([[0, 100, -1]])
    assert grid.blocked_mask().tolist() == [[False, True, True]]

    grid = make_grid([[0, 100, -1]])
    assert grid.blocked_mask(unknown_blocked=False).tolist() == [[False, True, False]]

    grid = make_grid([[49, 50, 51]])
    assert grid.blocked_mask().tolist() == [[False, True, True]]


def test_dilate():
    mask = np.zeros((5, 5), dtype=bool)
    mask[2, 2] = True
    result = dilate(mask, 0)
    assert result.tolist() == mask.tolist()
    assert result is not mask

    mask = np.zeros((5, 5), dtype=bool)
    mask[2, 2] = True
    result = dilate(mask, 1)
    assert int(result.sum()) == 5
    assert result[1, 2] and result[3, 2] and result[2, 1] and result[2, 3]
    assert not result[1, 1]

    mask = np.zeros((9, 9), dtype=bool)
    mask[4, 4] = True
    assert int(dilate(mask, 2).sum()) == 13

    mask = np.zeros((5, 5), dtype=bool)
    mask[0, 0] = True
    result = dilate(mask, 2)
    assert not result[4, 4]
    assert not result[0, 4]
    assert result[0, 2] and result[2, 0]


def test_inflate():
    cells = np.zeros((11, 11), dtype=np.int16)
    cells[5, 5] = OCCUPIED
    grid = GridMap(cells, 0.1, 0.0, 0.0)
    inflated = grid.inflate(0.2)
    assert not inflated.is_free(5, 7)
    assert not inflated.is_free(7, 5)
    assert inflated.is_free(5, 8)
    assert inflated.is_free(7, 7)

    cells = np.zeros((7, 7), dtype=np.int16)
    cells[3, 3] = OCCUPIED
    grid = GridMap(cells, 0.1, 0.0, 0.0)
    grid.inflate(0.3)
    assert grid.cells.sum() == OCCUPIED

    grid = GridMap(np.zeros((4, 6)), 0.05, -0.92, -0.93)
    inflated = grid.inflate(0.1)
    assert inflated.resolution == 0.05
    assert inflated.origin_x == -0.92
    assert inflated.origin_y == -0.93
    assert inflated.cells.shape == (4, 6)


def test_inflate_unknown_and_validation():
    grid = make_grid([[0]])
    with pytest.raises(ValueError):
        grid.inflate(-0.1)

    grid = make_grid([[0, UNKNOWN, 0]])
    inflated = grid.inflate(0.0)
    assert inflated.cells.tolist() == [[FREE, OCCUPIED, FREE]]

    grid = make_grid([[0, UNKNOWN, 0]])
    inflated = grid.inflate(0.0, unknown_blocked=False)
    assert inflated.cells.tolist() == [[FREE, FREE, FREE]]


def test_nearest_free_cell():
    grid = make_grid([[0, 0], [0, 0]])
    assert grid.nearest_free(0, 0, 0.1) == (0, 0)

    cells = np.full((7, 7), OCCUPIED, dtype=np.int16)
    cells[3, 6] = FREE
    cells[3, 0] = FREE
    grid = GridMap(cells, 1.0, 0.0, 0.0)
    assert grid.nearest_free(3, 4, 5.0) == (3, 6)


def test_nearest_free_radius():
    cells = np.full((7, 7), OCCUPIED, dtype=np.int16)
    cells[0, 0] = FREE
    grid = GridMap(cells, 1.0, 0.0, 0.0)
    assert grid.nearest_free(6, 6, 2.0) is None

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


def test_extended_to_keeps_alignment():
    grid = GridMap(np.zeros((10, 10)), 0.1, 0.0, 0.0)
    assert grid.extended_to([(0.5, 0.5)]) is grid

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


def test_extended_to_margin():
    grid = GridMap(np.zeros((10, 10)), 0.1, 0.0, 0.0)
    extended = grid.extended_to([(3.0, 0.5)], margin=0.2)
    row, col = extended.world_to_cell(3.2, 0.5)
    assert extended.in_bounds(row, col)

    grid = GridMap(np.zeros((4, 4)), 0.5, 1.0, 1.0)
    extended = grid.extended_to([(4.0, 1.0)])
    assert extended.origin_x == 1.0
    assert extended.height == 4
    assert extended.width > 4