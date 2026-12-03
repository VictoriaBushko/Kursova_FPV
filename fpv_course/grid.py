import math

import numpy as np

FREE = 0
OCCUPIED = 100
UNKNOWN = -1
OCCUPIED_THRESHOLD = 50


def dilate(mask, radius_cells):
    if radius_cells <= 0:
        return mask.copy()

    height, width = mask.shape
    result = mask.copy()
    limit = radius_cells * radius_cells

    for d_row in range(-radius_cells, radius_cells + 1):
        for d_col in range(-radius_cells, radius_cells + 1):
            if d_row == 0 and d_col == 0:
                continue
            if d_row * d_row + d_col * d_col > limit:
                continue

            src_rows = slice(max(0, -d_row), height - max(0, d_row))
            dst_rows = slice(max(0, d_row), height - max(0, -d_row))
            src_cols = slice(max(0, -d_col), width - max(0, d_col))
            dst_cols = slice(max(0, d_col), width - max(0, -d_col))

            result[dst_rows, dst_cols] |= mask[src_rows, src_cols]

    return result


class GridMap:

    def __init__(self, cells, resolution, origin_x, origin_y):
        cells = np.asarray(cells, dtype=np.int16)

        if cells.ndim != 2:
            raise ValueError("cells must be a two-dimensional array")
        if resolution <= 0.0:
            raise ValueError("resolution must be positive")

        self.cells = cells
        self.height, self.width = cells.shape
        self.resolution = float(resolution)
        self.origin_x = float(origin_x)
        self.origin_y = float(origin_y)

    @classmethod
    def from_flat(cls, data, width, height, resolution, origin_x, origin_y):
        if len(data) != width * height:
            raise ValueError("data length does not match width and height")

        cells = np.asarray(data, dtype=np.int16).reshape(height, width)
        return cls(cells, resolution, origin_x, origin_y)

    @classmethod
    def from_occupancy(cls, message):
        info = message.info
        return cls.from_flat(
            message.data,
            info.width,
            info.height,
            info.resolution,
            info.origin.position.x,
            info.origin.position.y,
        )

    def extended_to(self, points, margin=0.0):
        res = self.resolution
        left = bottom = right = top = 0
        right_edge = self.origin_x + self.width * res
        top_edge = self.origin_y + self.height * res

        for x, y in points:
            if x - margin < self.origin_x:
                left = max(
                    left,
                    math.ceil((self.origin_x - (x - margin)) / res - 1e-9),
                )
            if y - margin < self.origin_y:
                bottom = max(
                    bottom,
                    math.ceil((self.origin_y - (y - margin)) / res - 1e-9),
                )
            if x + margin >= right_edge:
                right = max(
                    right,
                    math.floor((x + margin - right_edge) / res + 1e-9) + 1,
                )
            if y + margin >= top_edge:
                top = max(
                    top,
                    math.floor((y + margin - top_edge) / res + 1e-9) + 1,
                )

        if left == 0 and bottom == 0 and right == 0 and top == 0:
            return self

        cells = np.full(
            (self.height + bottom + top, self.width + left + right),
            UNKNOWN,
            dtype=np.int16,
        )
        cells[bottom:bottom + self.height, left:left + self.width] = self.cells

        return GridMap(
            cells,
            res,
            self.origin_x - left * res,
            self.origin_y - bottom * res,
        )

    def world_to_cell(self, x, y):
        col = math.floor((x - self.origin_x) / self.resolution)
        row = math.floor((y - self.origin_y) / self.resolution)
        return row, col

    def cell_to_world(self, row, col):
        x = self.origin_x + (col + 0.5) * self.resolution
        y = self.origin_y + (row + 0.5) * self.resolution
        return x, y

    def cells_to_world(self, cells):
        return [self.cell_to_world(row, col) for row, col in cells]

    def in_bounds(self, row, col):
        return 0 <= row < self.height and 0 <= col < self.width

    def is_free(self, row, col):
        return self.in_bounds(row, col) and self.cells[row, col] == FREE

    def unknown_mask(self):
        return self.cells == UNKNOWN

    def blocked_mask(
        self,
        unknown_blocked=True,
        occupied_threshold=OCCUPIED_THRESHOLD,
    ):
        mask = self.cells >= occupied_threshold
        if unknown_blocked:
            mask = mask | (self.cells == UNKNOWN)
        return mask

    def inflate(
        self,
        radius,
        unknown_blocked=True,
        occupied_threshold=OCCUPIED_THRESHOLD,
    ):
        if radius < 0.0:
            raise ValueError("radius must not be negative")

        mask = self.blocked_mask(unknown_blocked, occupied_threshold)
        radius_cells = math.ceil(radius / self.resolution - 1e-9)
        inflated = dilate(mask, radius_cells)
        cells = np.where(inflated, OCCUPIED, FREE).astype(np.int16)

        return GridMap(cells, self.resolution, self.origin_x, self.origin_y)

    def nearest_free(self, row, col, max_radius):
        radius_cells = math.ceil(max_radius / self.resolution - 1e-9)
        best = None
        best_distance = None

        for d_row in range(-radius_cells, radius_cells + 1):
            for d_col in range(-radius_cells, radius_cells + 1):
                distance = math.hypot(d_row, d_col)
                if distance > radius_cells:
                    continue
                if not self.is_free(row + d_row, col + d_col):
                    continue
                if best_distance is None or distance < best_distance:
                    best = (row + d_row, col + d_col)
                    best_distance = distance

        return best