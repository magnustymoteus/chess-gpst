# mechinterp

A small GPT-style chess model trained from scratch on Lichess games (UCI moves only), to compare a
dense transformer with a weight-sparse one for mechanistic interpretability.

## Viewer

A local browser app to play against a checkpoint and look inside it while you play.

**Run it** (once: build the front end; it needs `pnpm`):

```bash
pnpm -C web install && pnpm -C web build
uv run python -m mechinterp.viewer        # then open http://127.0.0.1:8000
```

The server lists every `runs/<name>/model.pt`; pick one in the top bar. It uses the GPU when there is one.

**Developing the front end:** run the server as above and `pnpm -C web dev` in another terminal, then open
the Vite URL (it forwards `/api` to the server and reloads on save).

**What you see**

- *Game board* (left): click a piece, then a highlighted square. The model replies with its most likely
  **legal** move; if its top choice was illegal, the next-move panel says so. Arrows show its top 3 legal moves.
- *Next move*: the model's probabilities for the 10 most likely moves (illegal ones greyed out).
- *Layer slider*: which layer the tabs look at (`embed` = before the first block).
- *Neurons tab*: the MLP neurons that fire most at the current move; click one to see its activation at every
  move (and, tinted red on the middle board, the squares those moves landed on), and which moves its output
  weights push up or down (direct effect, approximate: ignores later layers). **Ablate** (×0) or **boost** (×2)
  it to see how the next-move probabilities change; interventions also change the moves the model plays.
- *Attention tab*: heads coloured by how focused they are; click one to see which earlier moves the last
  move attends to (blue on the move list and on the squares those moves landed on).
- *Logit lens tab*: the best next-move guesses read out after each layer, to see where the model "decides".
- *Board probe*: reserved; needs trained probes.

Activation views show what a neuron or head correlates with; ablation is the causal check.

**Tests:** `uv run pytest tests/viewer` and `pnpm -C web test`.
