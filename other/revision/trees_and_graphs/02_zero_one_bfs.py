# adjacency list, traversal O(V + E). bfs gives unweighted shortest paths; mark visited on enqueue.
# grids are implicit graphs (bounds check first). multi-source bfs seeds every source at dist 0.

from collections import deque 


# 1. cheapest_path_zero_one
# non-empty grid of 0/1. min cost from top-left to bottom-right, 4-directional moves.
# entering a cell costs its value; start is free. 1x1 -> 0.
# O(rows * cols) 0-1 bfs: 0-cost moves to deque front, 1-cost to back.
def cheapest_path_zero_one(grid: list[list[int]]) -> int:
    pass


# ---- try it ----
if __name__ == '__main__':
    # assert cheapest_path_zero_one([[0, 1, 1], [1, 1, 0], [1, 1, 0]]) == 2
    # assert cheapest_path_zero_one([[0, 0, 1], [1, 0, 1], [1, 0, 0]]) == 0
    pass
