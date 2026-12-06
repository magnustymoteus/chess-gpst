import pytest

from mechinterp.viewer.analysis import GameError, Intervention, analyze, neuron_info


def test_analyze_shapes_and_probs(loaded):
    r = analyze(loaded, ["e2e4", "e7e5"])
    c = loaded.config
    assert r["turn"] == "w" and r["moves_san"] == ["e4", "e5"]
    assert len(r["layers"]) == c["n_layers"] and len(r["lens_embed"]) == 3
    for layer in r["layers"]:
        assert len(layer["attention"]) == c["n_heads"]
        assert all(len(h["weights"]) == 3 for h in layer["attention"])
        assert abs(sum(layer["attention"][0]["weights"]) - 1) < 1e-4
        assert len(layer["lens"]) == 3 and len(layer["top_neurons"]) == 20
    ps = [m["p"] for m in r["next_moves"]]
    assert len(ps) == 10 and ps == sorted(ps, reverse=True) and all(0 <= p <= 1 for p in ps)
    assert all(m["move"] not in ("<pad>", "<bos>") for m in r["next_moves"])


def test_model_move_legal_and_raw_reported(loaded):
    for moves in ([], ["e2e4"], ["d2d4", "g8f6", "c2c4"]):
        r = analyze(loaded, moves)
        assert r["model_move"] in r["legal_moves"]
        assert r["raw_top1_legal"] == (r["raw_top1"] in r["legal_moves"])


def test_analyze_empty_game(loaded):  # player chose Black
    r = analyze(loaded, [])
    assert r["turn"] == "w" and r["moves_san"] == []
    assert all(h["weights"] == [1.0] and h["sharpness"] == 0.0
               for h in r["layers"][0]["attention"])


def test_interventions_add_intervened_list(loaded):
    assert analyze(loaded, ["e2e4"])["next_moves_intervened"] is None
    r = analyze(loaded, ["e2e4"], [Intervention(0, 3, 0.0)])
    assert len(r["next_moves_intervened"]) == 10


def test_game_over_position(loaded):  # fool's mate
    r = analyze(loaded, ["f2f3", "e7e5", "g2g4", "d8h4"])
    assert r["game_over"] == "0-1 checkmate"
    assert r["legal_moves"] == [] and r["model_move"] is None


def test_invalid_games_raise(loaded):
    for bad in (["e2e5"], ["zz"], ["g1f3", "g8f6", "f3g1", "f6g8"] * 64):
        with pytest.raises(GameError):
            analyze(loaded, bad)


def test_neuron_info(loaded):
    r = neuron_info(loaded, ["e2e4", "e7e5"], layer=1, neuron=7)
    assert len(r["activations"]) == 3
    assert len(r["pushes_up"]) == len(r["pushes_down"]) == 5
    ups = [x["w"] for x in r["pushes_up"]]
    downs = [x["w"] for x in r["pushes_down"]]
    assert ups == sorted(ups, reverse=True) and downs == sorted(downs)
    with pytest.raises(ValueError):
        neuron_info(loaded, [], layer=0, neuron=loaded.config["d_mlp"])


def test_layer_views_reflect_interventions(loaded):
    n = analyze(loaded, ["e2e4"])["layers"][0]["top_neurons"][0]["neuron"]
    r = analyze(loaded, ["e2e4"], [Intervention(0, n, 0.0)])
    assert n not in [t["neuron"] for t in r["layers"][0]["top_neurons"]]
    last_lens = [m["p"] for m in r["layers"][-1]["lens"]]
    assert last_lens == pytest.approx([m["p"] for m in r["next_moves_intervened"][:3]], abs=1e-5)
