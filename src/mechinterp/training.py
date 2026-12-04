import math
from dataclasses import dataclass, asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from mechinterp.data import GameDataset, get_batch
from mechinterp.model import ChessGPST
from mechinterp.sparsity import apply_topk_weight_sparsity, density_schedule
from mechinterp.tokenizer import VOCAB


# ---------- 1. config ----------
@dataclass
class Config:
    run_name: str = "dense-512"
    # model
    d_model: int = 512
    d_mlp: int = 2048
    n_heads: int = 8
    d_head: int = 64
    n_layers: int = 8
    act_frac: float = 1.0  # 0.25 for sparse
    max_len: int = 256
    # sparsity
    final_density: float = 1.0  # e.g. 0.01 for sparse
    anneal_frac: float = 0.5
    # training
    batch_size: int = 64
    base_lr: float = 3e-4
    total_steps: int = 100_000
    warmup_frac: float = 0.01
    log_every: int = 100
    eval_every: int = 2_000


# ---------- helpers ----------
def lr_at(step, cfg):
    warmup = max(1, int(cfg.warmup_frac * cfg.total_steps))
    if step < warmup:
        return cfg.base_lr * (step + 1) / warmup
    return cfg.base_lr * (
        1 - (step - warmup) / (cfg.total_steps - warmup)
    )  # linear decay to 0


def loss_fn(model, x, y):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x)
    return F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), ignore_index=0)


@torch.no_grad()
def evaluate(model, val, cfg, n_batches=50):
    losses = [
        loss_fn(model, *get_batch(val, cfg.batch_size, "cuda")).item()
        for _ in range(n_batches)
    ]
    return sum(losses) / len(losses)


def nonzero_frac(model):
    mats = [p for p in model.parameters() if p.dim() >= 2]
    return sum((p != 0).sum().item() for p in mats) / sum(p.numel() for p in mats)


def main(cfg, data_prefix="data/lichess"):
    # ---------- 2. setup ----------
    train, val = GameDataset(data_prefix, "train"), GameDataset(data_prefix, "val")
    model = ChessGPST(
        len(VOCAB),
        cfg.max_len,
        cfg.d_model,
        cfg.d_mlp,
        cfg.n_heads,
        cfg.n_layers,
        cfg.d_head,
        cfg.act_frac,
    ).cuda()
    opt = torch.optim.AdamW(model.parameters(), betas=(0.9, 0.95), weight_decay=0.1)
    anneal_steps = int(cfg.anneal_frac * cfg.total_steps)
    out_dir = Path("runs") / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- 3. training loop ----------
    for step in range(cfg.total_steps):
        rho = density_schedule(step, anneal_steps, cfg.final_density)  # 1.0 for dense
        for group in opt.param_groups:
            group["lr"] = lr_at(step, cfg) / math.sqrt(rho)  # sparser -> larger lr

        x, y = get_batch(train, cfg.batch_size, "cuda")
        loss = loss_fn(model, x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if cfg.final_density < 1.0:
            apply_topk_weight_sparsity(model, rho)

        if step % cfg.log_every == 0:
            print(
                f"step {step:6d}  loss {loss.item():.3f}  lr {opt.param_groups[0]['lr']:.2e}  density {rho:.3f}"
            )
        if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.total_steps:
            print(
                f"step {step + 1:6d}  val loss {evaluate(model, val, cfg):.3f}  nonzero {nonzero_frac(model):.4f}"
            )
            torch.save(
                {"model": model.state_dict(), "config": asdict(cfg), "step": step + 1},
                out_dir / "model.pt",
            )


if __name__ == "__main__":
    main(Config())
    # sparse run:
    # main(Config(run_name="sparse-1024-d0.01", d_model=1024, d_mlp=4096, n_heads=64,
    #             d_head=16, act_frac=0.25, final_density=0.01))
