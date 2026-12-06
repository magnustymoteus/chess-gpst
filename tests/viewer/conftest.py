from pathlib import Path

import pytest
import torch

from mechinterp.model import ChessGPST
from mechinterp.tokenizer import VOCAB

TINY = {
    "dense": dict(run_name="tiny-dense", d_model=64, d_mlp=256, n_heads=4, d_head=16,
                  n_layers=2, act_frac=1.0, max_len=256, final_density=1.0),
    "sparse": dict(run_name="tiny-sparse", d_model=64, d_mlp=256, n_heads=4, d_head=16,
                   n_layers=2, act_frac=0.25, max_len=256, final_density=0.05),
}


def build(cfg: dict) -> ChessGPST:
    torch.manual_seed(0)
    model = ChessGPST(len(VOCAB), cfg["max_len"], cfg["d_model"], cfg["d_mlp"], cfg["n_heads"],
                      cfg["n_layers"], cfg["d_head"], cfg["act_frac"])
    return model.eval()


@pytest.fixture(params=["dense", "sparse"])
def tiny_model(request) -> ChessGPST:
    return build(TINY[request.param])


@pytest.fixture(params=["dense", "sparse"])
def loaded(request, runs_dir):
    from mechinterp.viewer.analysis import load_checkpoint

    name = TINY[request.param]["run_name"]
    return load_checkpoint(runs_dir / name / "model.pt", torch.device("cpu"))


@pytest.fixture
def runs_dir(tmp_path) -> Path:
    runs = tmp_path / "runs"
    for cfg in TINY.values():
        (runs / cfg["run_name"]).mkdir(parents=True)
        torch.save({"model": build(cfg).state_dict(), "config": cfg, "step": 123},
                   runs / cfg["run_name"] / "model.pt")
    return runs
