from torch import nn
from mechinterp.sparsity import AbsTopK
from mechinterp.attention import SparseAttention


class Block(nn.Module):
    def __init__(self, d_model, d_mlp, n_heads, d_head=16, act_frac=0.25):
        super(Block, self).__init__()
        self.ln1 = nn.RMSNorm(d_model)
        self.attn = SparseAttention(d_model, n_heads, d_head=d_head, act_frac=act_frac)
        self.ln2 = nn.RMSNorm(d_model)
        self.fc_in = nn.Linear(d_model, d_mlp, bias=False)
        self.fc_out = nn.Linear(d_mlp, d_model, bias=False)

        # each k is a fraction of the width of the vector it acts on
        k_resid = max(1, int(act_frac * d_model))
        k_mlp = max(1, int(act_frac * d_mlp))
        self.mlp_topk_in = AbsTopK(k_resid)  # residual read  (width d_model)
        self.mlp_topk = AbsTopK(k_mlp)  # hidden neurons (width d_mlp)
        self.mlp_topk_out = AbsTopK(k_resid)  # residual write (width d_model)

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
