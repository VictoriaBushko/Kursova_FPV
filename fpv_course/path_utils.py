import math

SMOOTHING_MODES = ("none", "collinear", "once", "converge")


def direction(cell_a, cell_b):
    return cell_b[0] - cell_a[0], cell_b[1] - cell_a[1]


def remove_collinear(path):
    if len(path) < 3:
        return list(path)

    result = [path[0]]

    for index in range(1, len(path) - 1):
        before = direction(result[-1], path[index])
        after = direction(path[index], path[index + 1])
        cross = before[0] * after[1] - before[1] * after[0]
        dot = before[0] * after[0] + before[1] * after[1]
        if cross != 0 or dot < 0:
            result.append(path[index])

    result.append(path[-1])
    return result


def line_cells(start, goal):
    row, col = start
    d_row = abs(goal[0] - row)
    d_col = abs(goal[1] - col)
    step_row = 1 if goal[0] > row else -1
    step_col = 1 if goal[1] > col else -1
    error = d_col - d_row
    cells = [(row, col)]

    while (row, col) != goal:
        doubled = 2 * error
        move_col = doubled > -d_row
        move_row = doubled < d_col

        if move_col:
            error -= d_row
            col += step_col
        if move_row:
            error += d_col
            row += step_row

        cells.append((row, col))

    return cells


def line_of_sight(grid, start, goal):
    cells = line_cells(start, goal)

    for row, col in cells:
        if not grid.is_free(row, col):
            return False

    for (row_a, col_a), (row_b, col_b) in zip(cells, cells[1:]):
        if row_a != row_b and col_a != col_b:
            if not grid.is_free(row_b, col_a):
                return False
            if not grid.is_free(row_a, col_b):
                return False

    return True


def segment_cost(costs, cell_a, cell_b):
    cells = line_cells(cell_a, cell_b)
    total = 0.0

    for (row_a, col_a), (row_b, col_b) in zip(cells, cells[1:]):
        step = math.hypot(row_b - row_a, col_b - col_a)
        total += step * costs[row_b][col_b]

    return total


def to_cost_lists(cost_map):
    if cost_map is None:
        return None
    if hasattr(cost_map, "tolist"):
        return cost_map.tolist()
    return [list(row) for row in cost_map]


def smooth_once(grid, path, cost_map=None):
    if len(path) < 3:
        return list(path)

    costs = to_cost_lists(cost_map)
    cumulative = [0.0]

    if costs is not None:
        for cell_a, cell_b in zip(path, path[1:]):
            cumulative.append(cumulative[-1] + segment_cost(costs, cell_a, cell_b))

    result = [path[0]]
    anchor = 0

    while anchor < len(path) - 1:
        farthest = anchor + 1
        for candidate in range(len(path) - 1, anchor + 1, -1):
            if not line_of_sight(grid, path[anchor], path[candidate]):
                continue
            if costs is not None:
                shortcut = segment_cost(costs, path[anchor], path[candidate])
                replaced = cumulative[candidate] - cumulative[anchor]
                if shortcut > replaced + 1e-9:
                    continue
            farthest = candidate
            break
        result.append(path[farthest])
        anchor = farthest

    return result


def smooth_until_converged(grid, path, cost_map=None):
    current = list(path)

    while True:
        smoothed = smooth_once(grid, current, cost_map)
        if smoothed == current:
            return current
        current = smoothed


def smooth_path(grid, path, mode="converge", cost_map=None):
    if mode not in SMOOTHING_MODES:
        raise ValueError(f"unknown smoothing mode: {mode}")

    if mode == "none":
        return list(path)

    reduced = remove_collinear(path)

    if mode == "collinear":
        return reduced
    if mode == "once":
        return smooth_once(grid, reduced, cost_map)
    return smooth_until_converged(grid, reduced, cost_map)


def path_length(path, resolution=1.0):
    total = 0.0
    for cell_a, cell_b in zip(path, path[1:]):
        total += math.hypot(cell_b[0] - cell_a[0], cell_b[1] - cell_a[1])
    return total * resolution


def count_turns(path):
    turns = 0
    previous = None

    for cell_a, cell_b in zip(path, path[1:]):
        current = direction(cell_a, cell_b)
        if previous is not None:
            cross = previous[0] * current[1] - previous[1] * current[0]
            dot = previous[0] * current[0] + previous[1] * current[1]
            if cross != 0 or dot < 0:
                turns += 1
        previous = current

    return turns