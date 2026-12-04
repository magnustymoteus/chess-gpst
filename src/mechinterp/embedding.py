from torch import nn, arange


class PositionalEmbedding(nn.Module):
    def __init__(self, vocab_size, max_len, d_model):
        super(PositionalEmbedding, self).__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)

    def forward(self, x):
        _, T = x.shape
        positions = arange(T, device=x.device)
        return self.tok_emb(x) + self.pos_emb(positions)
