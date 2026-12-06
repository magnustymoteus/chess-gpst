"""Load checkpoints and run the model with interpretability hooks."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import torch
from torch import Tensor

from mechinterp.model import ChessGPST
from mechinterp.tokenizer import VOCAB
from mechinterp.transformer import Block


@dataclass
class LoadedModel:
    name: str
    model: ChessGPST
    config: dict
    step: int
    device: torch.device


def blocks(model: ChessGPST) -> list[Block]:
    return cast(list[Block], list(model.blocks))


@dataclass
class Intervention:
    layer: int
    neuron: int
    scale: float


@dataclass
class Trace:
    logits: Tensor  # (T, V)
    neurons: list[Tensor]  # per layer (T, d_mlp), after interventions
    patterns: list[Tensor]  # per layer (H, T, T)
    resid_embed: Tensor  # (T, d_model)
    resid: list[Tensor]  # per layer, block output (T, d_model)


def load_checkpoint(path: Path, device: torch.device) -> LoadedModel:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    c = ckpt["config"]
    model = ChessGPST(len(VOCAB), c["max_len"], c["d_model"], c["d_mlp"], c["n_heads"],
                      c["n_layers"], c["d_head"], c["act_frac"])
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    for block in blocks(model):
        block.attn.record_pattern = True
    return LoadedModel(Path(path).parent.name, model, c, ckpt["step"], device)


@torch.no_grad()
def run_with_hooks(lm: LoadedModel, ids: list[int],
                   interventions: Sequence[Intervention] = ()) -> Trace:
    model = lm.model
    rec: dict = {"neurons": {}, "patterns": {}, "resid": {}}
    handles = []

    def neuron_hook(layer):
        scales = [(iv.neuron, iv.scale) for iv in interventions if iv.layer == layer]

        def hook(module, inputs, out):
            if scales:
                out = out.clone()
                for n, s in scales:
                    out[..., n] *= s
            rec["neurons"][layer] = out[0]
            return out

        return hook

    def save(kind, layer):
        def hook(module, inputs, out):
            rec[kind][layer] = out[0]

        return hook

    try:
        handles.append(model.embed.register_forward_hook(save("resid", "embed")))
        for i, block in enumerate(blocks(model)):
            handles.append(block.register_forward_hook(save("resid", i)))
            handles.append(block.mlp_topk.register_forward_hook(neuron_hook(i)))
            handles.append(block.attn.hook_pattern.register_forward_hook(save("patterns", i)))
        logits = model(torch.tensor([ids], device=lm.device))[0]
    finally:
        for h in handles:
            h.remove()

    n = len(model.blocks)
    cpu = lambda t: t.detach().float().cpu()  # noqa: E731
    return Trace(
        logits=cpu(logits),
        neurons=[cpu(rec["neurons"][i]) for i in range(n)],
        patterns=[cpu(rec["patterns"][i]) for i in range(n)],
        resid_embed=cpu(rec["resid"]["embed"]),
        resid=[cpu(rec["resid"][i]) for i in range(n)],
    )
