import io
import torch
import sys
from array import array
from multiprocessing import Pool

import chess.pgn
import numpy as np

from mechinterp.tokenizer import encode


def good(h):
    try:
        elo = min(int(h["WhiteElo"]), int(h["BlackElo"]))
        base, inc = map(int, h["TimeControl"].split("+"))
    except (KeyError, ValueError):  # "?" Elo or "-" time control
        return False
    return elo >= 1500 and base + 40 * inc >= 180 and h.get("Termination") == "Normal"


def split_games(f):
    """Cut the PGN text into one string per game (every game starts with [Event ...])."""
    buf = []
    for line in f:
        if line.startswith("[Event ") and buf:
            yield "".join(buf)
            buf = []
        buf.append(line)
    if buf:
        yield "".join(buf)


def parse(text, max_plies=255):
    """Runs in a worker process: one game's text -> token ids, or None if filtered out."""
    game = chess.pgn.read_game(io.StringIO(text))
    if game is None:
        return None
    moves = [m.uci() for m in game.mainline_moves()]
    if good(game.headers) and 1 <= len(moves) <= max_plies:
        return encode(moves)
    return None


def preprocess(f, out_prefix, max_games, workers=12):
    tokens, offsets = array("H"), array("q", [0])
    with Pool(workers) as pool:
        for ids in pool.imap(parse, split_games(f), chunksize=256):
            if ids:
                tokens.extend(ids)
                offsets.append(len(tokens))
                if len(offsets) > max_games:
                    break
    np.save(f"{out_prefix}_tokens.npy", np.array(tokens, dtype=np.uint16))
    np.save(f"{out_prefix}_offsets.npy", np.array(offsets, dtype=np.int64))


class GameDataset:
    def __init__(self, prefix, split, val_frac=0.01):
        self.tokens = np.load(f"{prefix}_tokens.npy", mmap_mode="r")
        offsets = np.load(f"{prefix}_offsets.npy")
        n_val = max(
            1, int((len(offsets) - 1) * val_frac)
        )  # last 1% of games = validation
        self.offsets = offsets[-n_val - 1 :] if split == "val" else offsets[:-n_val]

    def __len__(self):
        return len(self.offsets) - 1

    def game(self, i):
        return self.tokens[self.offsets[i] : self.offsets[i + 1]]


def get_batch(ds, batch_size, device):
    games = [ds.game(i) for i in np.random.randint(len(ds), size=batch_size)]
    x = np.zeros((batch_size, max(len(g) for g in games)), dtype=np.int64)  # 0 = <pad>
    for row, g in enumerate(games):
        x[row, : len(g)] = g
    x = torch.from_numpy(x).to(device)
    return x[:, :-1], x[:, 1:]  # inputs, targets


if __name__ == "__main__":
    # zstd -dc lichess.pgn.zst | python -m mechinterp.data data/lichess 6000000
    preprocess(sys.stdin, sys.argv[1], int(sys.argv[2]))
