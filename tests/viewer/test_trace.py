import torch

from mechinterp.viewer.analysis import Intervention, load_checkpoint, run_with_hooks


def test_load_checkpoint(runs_dir):
    lm = load_checkpoint(runs_dir / "tiny-dense" / "model.pt", torch.device("cpu"))
    assert lm.name == "tiny-dense" and lm.step == 123 and not lm.model.training
    assert all(b.attn.record_pattern for b in lm.model.blocks)


def test_trace_logits_match_plain_forward(loaded):
    ids = [1, 851, 1555, 437]
    plain = loaded.model(torch.tensor([ids]))[0]
    assert torch.allclose(run_with_hooks(loaded, ids).logits, plain, atol=1e-5)


def test_trace_shapes(loaded):
    tr = run_with_hooks(loaded, [1, 851, 1555])
    c = loaded.config
    assert len(tr.neurons) == len(tr.patterns) == len(tr.resid) == c["n_layers"]
    assert tr.neurons[0].shape == (3, c["d_mlp"])
    assert tr.patterns[0].shape == (c["n_heads"], 3, 3)
    assert torch.allclose(tr.patterns[0].sum(-1), torch.ones(c["n_heads"], 3), atol=1e-5)
    assert tr.resid_embed.shape == tr.resid[0].shape == (3, c["d_model"])


def test_ablation_zeroes_neuron_and_changes_logits(loaded):
    ids = [1, 851, 1555]
    base = run_with_hooks(loaded, ids)
    n = int(base.neurons[0][-1].abs().argmax())
    abl = run_with_hooks(loaded, ids, [Intervention(0, n, 0.0)])
    assert torch.all(abl.neurons[0][:, n] == 0)
    assert not torch.allclose(abl.logits, base.logits)


def test_boost_scales_neuron(loaded):
    ids = [1, 851, 1555]
    base = run_with_hooks(loaded, ids)
    n = int(base.neurons[0][-1].abs().argmax())
    boosted = run_with_hooks(loaded, ids, [Intervention(0, n, 2.0)])
    assert torch.allclose(boosted.neurons[0][:, n], 2 * base.neurons[0][:, n])


def test_hooks_removed_after_run(loaded):
    ids = [1, 851, 1555]
    before = loaded.model(torch.tensor([ids]))
    run_with_hooks(loaded, ids, [Intervention(0, 0, 0.0)])
    assert torch.allclose(loaded.model(torch.tensor([ids])), before)
