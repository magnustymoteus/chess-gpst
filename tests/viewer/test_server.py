import shutil

import pytest
import torch
from fastapi.testclient import TestClient

from mechinterp.viewer.server import ModelRegistry, create_app


@pytest.fixture
def client(runs_dir, tmp_path):
    return TestClient(create_app(runs_dir, tmp_path / "no-dist"))


def test_models_lists_runs(client):
    names = {m["name"]: m for m in client.get("/api/models").json()}
    assert set(names) == {"tiny-dense", "tiny-sparse"}
    assert names["tiny-dense"]["step"] == 123 and names["tiny-dense"]["error"] is None


def test_analyze_ok(client):
    r = client.post("/api/analyze", json={"model": "tiny-sparse", "moves": ["e2e4"]})
    assert r.status_code == 200 and r.json()["model_move"] in r.json()["legal_moves"]


def test_analyze_errors(client):
    assert client.post("/api/analyze", json={"model": "tiny-dense", "moves": ["e2e5"]}).status_code == 400
    long = ["g1f3", "g8f6", "f3g1", "f6g8"] * 64
    assert client.post("/api/analyze", json={"model": "tiny-dense", "moves": long}).status_code == 400
    assert client.post("/api/analyze", json={"model": "nope", "moves": []}).status_code == 404


def test_neuron_endpoint(client):
    ok = client.post("/api/neuron", json={"model": "tiny-dense", "moves": [], "layer": 0, "neuron": 1})
    assert ok.status_code == 200 and len(ok.json()["activations"]) == 1
    bad = client.post("/api/neuron", json={"model": "tiny-dense", "moves": [], "layer": 9, "neuron": 1})
    assert bad.status_code == 400


def test_registry_lru(runs_dir):
    shutil.copytree(runs_dir / "tiny-dense", runs_dir / "tiny-copy")
    reg = ModelRegistry(runs_dir, torch.device("cpu"), capacity=2)
    for name in ("tiny-dense", "tiny-sparse", "tiny-dense", "tiny-copy"):
        reg.get(name)
    assert reg.loaded_names() == ["tiny-dense", "tiny-copy"]


def test_broken_checkpoint_listed_with_error(runs_dir, tmp_path):
    (runs_dir / "broken").mkdir()
    (runs_dir / "broken" / "model.pt").write_bytes(b"junk")
    models = {m["name"]: m for m in TestClient(create_app(runs_dir, tmp_path / "x")).get("/api/models").json()}
    assert models["broken"]["error"]


def test_serves_built_frontend(runs_dir, tmp_path):
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist" / "index.html").write_text("<p>viewer</p>")
    assert "viewer" in TestClient(create_app(runs_dir, tmp_path / "dist")).get("/").text
