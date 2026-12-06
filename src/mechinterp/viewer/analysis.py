"""Load checkpoints and run the model with interpretability hooks."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import chess
import torch
from torch import Tensor

from mechinterp.model import ChessGPST
from mechinterp.tokenizer import VOCAB, encode, stoi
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


# ---------------------------------------------------------------- responses

MAX_PLIES = 255
SPECIALS = 2  # ids 0 (<pad>) and 1 (<bos>) are never listed as moves


class GameError(ValueError):
    """The move list is not a legal game the model can read."""


def board_from_moves(moves: list[str]) -> chess.Board:
    if len(moves) > MAX_PLIES:
        raise GameError(f"game too long: {len(moves)} plies (max {MAX_PLIES})")
    board = chess.Board()
    for i, uci in enumerate(moves):
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            raise GameError(f"invalid move {uci!r} at ply {i + 1}") from None
        if move not in board.legal_moves:
            raise GameError(f"illegal move {uci} at ply {i + 1}")
        board.push(move)
    return board


def sharpness(weights: Tensor) -> float:
    """1 - entropy / max entropy: 0 = spread evenly, 1 = all on one token."""
    if len(weights) <= 1:
        return 0.0
    w = weights.clamp_min(1e-12)
    entropy = -(w * w.log()).sum()
    return float((1 - entropy / math.log(len(weights))).clamp(0, 1))


def move_entries(logits: Tensor, board: chess.Board, k: int) -> list[dict]:
    probs = torch.softmax(logits, -1)
    ranked = probs.clone()
    ranked[:SPECIALS] = -1
    out = []
    for i in ranked.topk(k).indices.tolist():
        move = chess.Move.from_uci(VOCAB[i])
        legal = move in board.legal_moves
        out.append({"move": VOCAB[i], "san": board.san(move) if legal else None,
                    "p": float(probs[i]), "legal": legal})
    return out


def best_legal(logits: Tensor, board: chess.Board) -> str | None:
    legal = [stoi[m.uci()] for m in board.legal_moves]
    if not legal:
        return None
    return VOCAB[max(legal, key=lambda i: float(logits[i]))]


def raw_top1(logits: Tensor) -> str:
    return VOCAB[SPECIALS + int(logits[SPECIALS:].argmax())]


@torch.no_grad()
def lens_logits(lm: LoadedModel, resid_row: Tensor) -> Tensor:
    x = resid_row.to(lm.device)
    return lm.model.unembed(lm.model.norm(x)).float().cpu()


def game_over(board: chess.Board) -> str | None:
    outcome = board.outcome()
    return None if outcome is None else f"{outcome.result()} {outcome.termination.name.lower()}"


def sans(moves: list[str]) -> list[str]:
    board, out = chess.Board(), []
    for uci in moves:
        move = chess.Move.from_uci(uci)
        out.append(board.san(move))
        board.push(move)
    return out


def analyze(lm: LoadedModel, moves: list[str], interventions: Sequence[Intervention] = (),
            top_neurons: int = 20) -> dict:
    board = board_from_moves(moves)
    ids = encode(moves)
    base = run_with_hooks(lm, ids)
    used = run_with_hooks(lm, ids, interventions) if interventions else base
    last = used.logits[-1]

    # every per-layer view describes the model as it runs now, interventions included
    layers = []
    for i in range(len(used.neurons)):
        acts = used.neurons[i][-1]
        top = acts.abs().topk(min(top_neurons, len(acts))).indices.tolist()
        pattern = used.patterns[i][:, -1, :]  # (H, T): what the last position attends to
        layers.append({
            "top_neurons": [{"neuron": n, "act": float(acts[n])} for n in top],
            "attention": [{"head": h, "weights": pattern[h].tolist(),
                           "sharpness": sharpness(pattern[h])} for h in range(len(pattern))],
            "lens": move_entries(lens_logits(lm, used.resid[i][-1]), board, 3),
        })

    top1 = raw_top1(last)
    return {
        "fen": board.fen(),
        "turn": "w" if board.turn == chess.WHITE else "b",
        "legal_moves": [m.uci() for m in board.legal_moves],
        "game_over": game_over(board),
        "moves_san": sans(moves),
        "model_move": best_legal(last, board),
        "raw_top1": top1,
        "raw_top1_legal": chess.Move.from_uci(top1) in board.legal_moves,
        "next_moves": move_entries(base.logits[-1], board, 10),
        "next_moves_intervened": move_entries(last, board, 10) if interventions else None,
        "layers": layers,
        "lens_embed": move_entries(lens_logits(lm, used.resid_embed[-1]), board, 3),
    }


@torch.no_grad()
def neuron_info(lm: LoadedModel, moves: list[str], layer: int, neuron: int,
                interventions: Sequence[Intervention] = ()) -> dict:
    c = lm.config
    if not 0 <= layer < c["n_layers"]:
        raise ValueError(f"layer {layer} out of range (0..{c['n_layers'] - 1})")
    if not 0 <= neuron < c["d_mlp"]:
        raise ValueError(f"neuron {neuron} out of range (0..{c['d_mlp'] - 1})")
    board_from_moves(moves)
    trace = run_with_hooks(lm, encode(moves), interventions)

    model = lm.model
    w_out = blocks(model)[layer].fc_out.weight[:, neuron]  # (d_model,)
    direct = ((w_out * model.norm.weight) @ model.unembed.weight.T).float().cpu()
    direct[:SPECIALS] = float("nan")
    order = direct.nan_to_num(float("-inf")).argsort(descending=True).tolist()
    up = order[:5]
    down = direct.nan_to_num(float("inf")).argsort().tolist()[:5]
    return {
        "activations": trace.neurons[layer][:, neuron].tolist(),
        "pushes_up": [{"move": VOCAB[i], "w": float(direct[i])} for i in up],
        "pushes_down": [{"move": VOCAB[i], "w": float(direct[i])} for i in down],
    }
