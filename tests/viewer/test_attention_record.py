import torch

from mechinterp.attention import SparseAttention


def test_record_pattern_defaults_false():
    assert SparseAttention(64, 4).record_pattern is False


def test_record_pattern_matches_fast_path(tiny_model):
    ids = torch.tensor([[1, 5, 9, 200, 37]])
    fast = tiny_model(ids)
    for block in tiny_model.blocks:
        block.attn.record_pattern = True
    assert torch.allclose(tiny_model(ids), fast, atol=1e-5)


def test_hook_pattern_fires_only_when_recording(tiny_model):
    seen = []
    tiny_model.blocks[0].attn.hook_pattern.register_forward_hook(
        lambda m, i, o: seen.append(o.shape)
    )
    tiny_model(torch.tensor([[1, 5, 9]]))
    assert seen == []
    tiny_model.blocks[0].attn.record_pattern = True
    tiny_model(torch.tensor([[1, 5, 9]]))
    assert seen == [torch.Size([1, 4, 3, 3])]
