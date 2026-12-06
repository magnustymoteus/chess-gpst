import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from mechinterp.sparsity import AbsTopK


class SparseAttention(nn.Module):
    def __init__(self, d_model, n_heads, d_head=16, act_frac=0.25, attn_sink=False):
        super().__init__()
        self.n_heads, self.d_head = n_heads, d_head
        d_attn = n_heads * d_head

        # separate matrices -> each gets its own top-k weight budget and hook point
        self.W_Q = nn.Linear(d_model, d_attn, bias=False)
        self.W_K = nn.Linear(d_model, d_attn, bias=False)
        self.W_V = nn.Linear(d_model, d_attn, bias=False)
        self.W_O = nn.Linear(d_attn, d_model, bias=False)

        # activation sparsity at the node locations (Gao et al. Fig. 12)
        self.topk_in = AbsTopK(max(1, int(act_frac * d_model)))  # residual read
        self.topk_q = AbsTopK(max(1, int(act_frac * d_attn)))
        self.topk_k = AbsTopK(max(1, int(act_frac * d_attn)))
        self.topk_v = AbsTopK(max(1, int(act_frac * d_attn)))
        self.topk_out = AbsTopK(max(1, int(act_frac * d_model)))  # residual write

        # optional attention sink: one learnable "attend to nothing" logit per head
        self.sink = nn.Parameter(torch.zeros(n_heads)) if attn_sink else None

        # identity modules = named places to attach hooks for interp
        self.hook_pattern = nn.Identity()
        self.hook_z = nn.Identity()

        # viewer/analysis: always take the explicit path so hook_pattern fires
        self.record_pattern = False

    def split_heads(self, t):  # (B, T, H*dh) -> (B, H, T, dh)
        B, T, _ = t.shape
        return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

    def forward(self, x, return_pattern=False):  # x: (B, T, d_model), already RMSNormed
        B, T, _ = x.shape
        x = self.topk_in(x)
        q = self.split_heads(self.topk_q(self.W_Q(x)))
        k = self.split_heads(self.topk_k(self.W_K(x)))
        v = self.split_heads(self.topk_v(self.W_V(x)))

        if self.sink is None and not return_pattern and not self.record_pattern:
            # fast path for training: fused kernel, never stores the T x T pattern
            z = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            # explicit path for analysis (and for sinks)
            scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)  # (B, H, T, T)
            causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            scores = scores.masked_fill(~causal, float("-inf"))
            if self.sink is not None:
                sink = self.sink.view(1, -1, 1, 1).expand(
                    B, -1, T, 1
                )  # extra "nothing" column
                pattern = torch.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[
                    ..., :T
                ]
            else:
                pattern = torch.softmax(scores, dim=-1)
            pattern = self.hook_pattern(pattern)
            z = pattern @ v  # (B, H, T, dh)

        z = self.hook_z(z.transpose(1, 2).reshape(B, T, -1))  # merge heads
        return self.topk_out(self.W_O(z))
