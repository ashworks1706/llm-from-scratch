# only a dag has a topo order. kahn: queue indegree-0 nodes, decrement neighbors on pop.
# fewer outputs than nodes = cycle. O(V + E); a heap instead of a queue gives smallest-first.

from collections import deque


# 1. longest_chain
# number of nodes on the longest directed path. single node -> 1, empty -> 0, cycle -> ValueError.
# dp over topo order: best[v] = 1 + max best[pred].
def longest_chain(nodes: list[str], edges: list[tuple[str, str]]) -> int:
    pass


# ---- try it ----
if __name__ == '__main__':
    # assert longest_chain(['a', 'b', 'c', 'd'], [('a', 'b'), ('b', 'c'), ('a', 'd')]) == 3
    pass
