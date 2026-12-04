from torch import nn


class PositionalEmbedding(nn.Module):
    def __init__(self, vocab_size, max_len, d_model):
        super(PositionalEmbedding, self).__init__()
        tok_emb = nn.Embedding(vocab_size, d_model)
        pos_emb = nn.Embedding(max_len, d_model)

    def forward(self, x):

        return x
