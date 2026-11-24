# a*: dijkstra ordered by g + h instead of g. h must never overestimate (admissible), so the
# first time the goal is popped its g is the shortest. no decrease-key: push again, skip stale.

import heapq


# 1. a_star_grid
# 0 open, 1 wall; start/goal are (row, col). 4-directional unit steps onto open cells only.
# return min steps, -1 if no path. start == goal -> 0. start or goal is a wall -> -1.
# h = manhattan distance; heap entries (g + h, g, cell).
def a_star_grid(grid: list[list[int]], start: tuple[int, int], goal: tuple[int, int]) -> int:
    pass


# ---- try it ----
if __name__ == '__main__':
    # assert a_star_grid([[0, 0, 0], [1, 1, 0], [0, 0, 0]], (0, 0), (2, 0)) == 6
    pass
