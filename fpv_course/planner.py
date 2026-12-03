import heapq
import itertools
import math
import time
from dataclasses import dataclass, field

import numpy as np

from .grid import FREE

STRAIGHT_COST = 1.0
DIAGONAL_COST = math.sqrt(2.0)

STATUS_OK = "ok"
STATUS_START_BLOCKED = "start_blocked"
STATUS_GOAL_BLOCKED = "goal_blocked"
STATUS_NO_PATH = "no_path"

NEIGHBORS_4 = (
    (-1, 0, STRAIGHT_COST),
    (1, 0, STRAIGHT_COST),
    (0, -1, STRAIGHT_COST),
    (0, 1, STRAIGHT_COST),
)

NEIGHBORS_8 = NEIGHBORS_4 + (
    (-1, -1, DIAGONAL_COST),
    (-1, 1, DIAGONAL_COST),
    (1, -1, DIAGONAL_COST),
    (1, 1, DIAGONAL_COST),
)


def manhattan(d_row, d_col):
    return float(d_row + d_col)


def diagonal(d_row, d_col):
    return (d_row + d_col) + (DIAGONAL_COST - 2.0) * min(d_row, d_col)


def euclidean(d_row, d_col):
    return math.hypot(d_row, d_col)


def zero(d_row, d_col):
    return 0.0


HEURISTICS = {
    "manhattan": manhattan,
    "diagonal": diagonal,
    "euclidean": euclidean,
    "zero": zero,
}


@dataclass(frozen=True)
class PlannerConfig:
    neighbors: int = 8
    heuristic: str = "diagonal"
    weight: float = 1.0

    def __post_init__(self):
        if self.neighbors not in (4, 8):
            raise ValueError("neighbors must be 4 or 8")
        if self.heuristic not in HEURISTICS:
            raise ValueError(f"unknown heuristic: {self.heuristic}")
        if self.weight < 0.0:
            raise ValueError("weight must not be negative")


VARIANTS = {
    "A": PlannerConfig(neighbors=4, heuristic="manhattan", weight=1.0),
    "B": PlannerConfig(neighbors=8, heuristic="diagonal", weight=1.0),
    "C": PlannerConfig(neighbors=8, heuristic="diagonal", weight=1.5),
    "D": PlannerConfig(neighbors=8, heuristic="zero", weight=0.0),
}


@dataclass
class PlanResult:
    status: str
    path: list = field(default_factory=list)
    cost: float = 0.0
    expanded: int = 0
    straight_moves: int = 0
    diagonal_moves: int = 0
    planning_time_ms: float = 0.0

    @property
    def found(self):
        return self.status == STATUS_OK


def count_moves(path):
    straight = 0
    diagonal_moves = 0

    for (row_a, col_a), (row_b, col_b) in zip(path, path[1:]):
        if row_a != row_b and col_a != col_b:
            diagonal_moves += 1
        else:
            straight += 1

    return straight, diagonal_moves


def build_path(parent, goal):
    path = [goal]
    while path[-1] in parent:
        path.append(parent[path[-1]])
    path.reverse()
    return path


def search(grid, start, goal, config, cost_map=None):
    if not grid.is_free(*start):
        return PlanResult(STATUS_START_BLOCKED)
    if not grid.is_free(*goal):
        return PlanResult(STATUS_GOAL_BLOCKED)
    if start == goal:
        return PlanResult(STATUS_OK, path=[start])

    if cost_map is not None:
        cost_map = np.asarray(cost_map, dtype=float)
        if cost_map.shape != grid.cells.shape:
            raise ValueError("cost_map must match the grid shape")
        if cost_map.min() < 1.0:
            raise ValueError("cost_map values must not be below 1.0")
        costs = cost_map.tolist()
    else:
        costs = None

    free = (grid.cells == FREE).tolist()
    height = grid.height
    width = grid.width

    def is_free(row, col):
        return 0 <= row < height and 0 <= col < width and free[row][col]

    heuristic = HEURISTICS[config.heuristic]
    neighbors = NEIGHBORS_8 if config.neighbors == 8 else NEIGHBORS_4
    weight = config.weight

    counter = itertools.count()
    g_cost = {start: 0.0}
    parent = {}
    closed = set()
    expanded = 0

    start_priority = weight * heuristic(
        abs(goal[0] - start[0]), abs(goal[1] - start[1])
    )
    open_heap = [(start_priority, next(counter), start)]

    while open_heap:
        _, _, current = heapq.heappop(open_heap)

        if current in closed:
            continue

        closed.add(current)
        expanded += 1

        if current == goal:
            path = build_path(parent, goal)
            straight, diagonal_moves = count_moves(path)
            return PlanResult(
                STATUS_OK,
                path=path,
                cost=g_cost[goal],
                expanded=expanded,
                straight_moves=straight,
                diagonal_moves=diagonal_moves,
            )

        row, col = current

        for d_row, d_col, step_cost in neighbors:
            n_row = row + d_row
            n_col = col + d_col
            neighbor = (n_row, n_col)

            if neighbor in closed or not is_free(n_row, n_col):
                continue

            if d_row != 0 and d_col != 0:
                if not is_free(row + d_row, col):
                    continue
                if not is_free(row, col + d_col):
                    continue

            if costs is not None:
                step_cost = step_cost * costs[n_row][n_col]

            tentative = g_cost[current] + step_cost

            if tentative < g_cost.get(neighbor, math.inf):
                g_cost[neighbor] = tentative
                parent[neighbor] = current
                priority = tentative + weight * heuristic(
                    abs(goal[0] - n_row), abs(goal[1] - n_col)
                )
                heapq.heappush(open_heap, (priority, next(counter), neighbor))

    return PlanResult(STATUS_NO_PATH, expanded=expanded)


def plan(grid, start, goal, config, cost_map=None):
    started = time.perf_counter()
    result = search(grid, start, goal, config, cost_map)
    result.planning_time_ms = (time.perf_counter() - started) * 1000.0
    return result