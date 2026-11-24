# a vit's learned position embeddings are tied to the patch grid it was trained on. to run at a new
# resolution, resize the grid of embeddings instead of retraining. (patchify itself is practised
# on tensortonic, see revision/README.md.)

import torch


# 1. interpolate_pos_embed
# pos (old_grid^2, dim), row-major -> (new_grid^2, dim).
# reshape to (1, dim, old, old), bicubic resize to (new, new), flatten back.
# new_grid == old_grid -> values unchanged.
def interpolate_pos_embed(pos: torch.Tensor, old_grid: int, new_grid: int) -> torch.Tensor:
    pass


# ---- try it ----
if __name__ == '__main__':
    # assert interpolate_pos_embed(torch.randn(196, 768), 14, 16).shape == (256, 768)
    # pos = torch.randn(196, 768); assert torch.allclose(interpolate_pos_embed(pos, 14, 14), pos)
    pass
