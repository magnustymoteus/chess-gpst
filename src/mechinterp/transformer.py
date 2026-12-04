from torch import nn
from src.mechinterp.sparsity import AbsTopK
from src.mechinterp.attention import SparseAttention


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
        return x
