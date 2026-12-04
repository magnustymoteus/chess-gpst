from torch import nn
from mechinterp.sparsity import AbsTopK
from mechinterp.attention import SparseAttention


class Block(nn.Module):
    def __init__(self, d_model, d_mlp, n_heads, k_mlp, k_resid):
        super(Block, self).__init__()
        self.ln1 = nn.RMSNorm(d_model)
        self.attn = SparseAttention(d_model, n_heads)
        self.ln2 = nn.RMSNorm(d_model)
        self.fc_in = nn.Linear(d_model, d_mlp)
        self.fc_out = nn.Linear(d_mlp, d_model)

        self.mlp_topk = AbsTopK(k_mlp)
        self.mlp_topk_in = AbsTopK(k_mlp)
        self.mlp_topk_out = AbsTopK(k_mlp)
        self.resid_topk = AbsTopK(k_resid)

    def forward(self, x):
        x = x + self.attn(
            self.ln1(x)
        )  # attention already sparsifies its own read and write

        h = self.mlp_topk_in(self.ln2(x))  # read:  the MLP looks at only a few channels
        h = self.mlp_topk(
            nn.functional.gelu(self.fc_in(h))
        )  # hidden: only a few neurons fire
        x = x + self.mlp_topk_out(
            self.fc_out(h)
        )  # write: the MLP adds only a few notes
        return x
