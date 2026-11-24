# param count is arithmetic over the config: sum every weight matrix and norm.
# (kv cache capacity planning is practised on tensortonic, see revision/README.md.)

from dataclasses import dataclass


# llama-style decoder sizes. ffn_hidden = swiglu inner width; tied_embeddings = head reuses
# the embedding matrix.
@dataclass
class Cfg:
    vocab: int
    dim: int
    layers: int
    n_heads: int
    n_kv_heads: int
    ffn_hidden: int
    tied_embeddings: bool = False


# 1. param_count
# total params (int), no biases. head_dim = dim // n_heads.
#   embedding: vocab*dim
#   per layer: q, o: dim*dim each; k, v: dim * (n_kv_heads*head_dim) each;
#              swiglu gate, up, down: dim*ffn_hidden each; 2 rmsnorms of dim
#   final rmsnorm: dim. lm head: dim*vocab, omitted if tied_embeddings.
def param_count(c: Cfg) -> int:
    pass


# ---- try it ----
if __name__ == '__main__':
    tiny = Cfg(vocab=10, dim=4, layers=1, n_heads=2, n_kv_heads=1, ffn_hidden=8)
    llama = Cfg(128256, 4096, 32, 32, 8, 14336)
    # assert param_count(tiny) == 236
    # assert param_count(Cfg(10, 4, 1, 2, 1, 8, tied_embeddings=True)) == 196
    # assert param_count(llama) == 8030261248
    pass
