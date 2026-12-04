from torch import nn
from mechinterp.transformer import Block
from mechinterp.embedding import PositionalEmbedding


class ChessGPST(nn.Module):
    def __init__(
        self, vocab_size, max_len, d_model, d_mlp, n_heads, k_mlp, k_resid, n_layers
    ):
        super(ChessGPST, self).__init__()
        self.embed = PositionalEmbedding(vocab_size, max_len, d_model)
        self.blocks = nn.ModuleList(
            [Block(d_model, d_mlp, n_heads, k_mlp, k_resid) for _ in range(n_layers)]
        )
        self.norm = nn.RMSNorm(d_model)
        self.unembed = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        x = self.embed(x)
        for block in self.blocks:
            x = block(x)
        return self.unembed(self.norm(x))
