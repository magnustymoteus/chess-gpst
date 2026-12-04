import torch
import torch.nn as nn


@torch.no_grad()
def apply_topk_weight_sparsity(model: nn.Module, density: float):
    """Keep the top `density` fraction of weights (by |w|) in every matrix; zero the rest."""
    for name, p in model.named_parameters():
        if p.dim() < 2:  # skip biases / norm gains
            continue
        k = max(1, int(density * p.numel()))
        flat = p.abs().flatten()
        thresh = flat.kthvalue(flat.numel() - k + 1).values
        p.mul_((p.abs() >= thresh).to(p.dtype))


def density_schedule(step, total_anneal_steps, final_density):
    """Linearly anneal from dense (1.0) down to final_density."""
    if step >= total_anneal_steps:
        return final_density
    frac = step / total_anneal_steps
    return 1.0 - frac * (1.0 - final_density)


class AbsTopK(nn.Module):
    """Optional activation sparsity: keep k largest-|x| entries along last dim."""

    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        idx = x.abs().topk(self.k, dim=-1).indices
        mask = torch.zeros_like(x).scatter_(-1, idx, 1.0)
        return x * mask
