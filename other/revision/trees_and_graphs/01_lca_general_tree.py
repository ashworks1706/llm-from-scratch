# solve each node from its children's answers.
# recursion depth = height, O(n) when skewed, and python stops near 1000 frames.

class TreeNode:
    def __init__(self, val: int = 0, left: 'TreeNode | None' = None, right: 'TreeNode | None' = None):
        self.val = val
        self.left = left
        self.right = right


# 1. lca_binary_tree
# value of the lowest node with both p and q in its subtree; a node is its own ancestor.
# values unique, tree unordered (not a bst), p != q both present. root None -> None.
# O(n) postorder: return the node when both sides report a hit.
def lca_binary_tree(root: TreeNode | None, p: int, q: int) -> int | None:
    pass


# ---- try it ----
if __name__ == '__main__':
    T = TreeNode
    tree = T(3, T(5, T(6), T(2, T(7), T(4))), T(1, T(0), T(8)))
    # assert (lca_binary_tree(tree, 5, 1), lca_binary_tree(tree, 5, 4), lca_binary_tree(tree, 7, 4)) == (3, 5, 2)
    pass
