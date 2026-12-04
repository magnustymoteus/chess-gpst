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
        self.resid_topk = AbsTopK(k_resid)

    def forward(self, x):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h)
        x = x + a

        h = nn.GELU(self.fc_in(self.ln2(x)))
        h = self.mlp_topk(h)
        x = x + self.fc_out(h)

        x = self.resid_topk(x)
        return x
