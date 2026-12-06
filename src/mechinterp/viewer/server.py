"""FastAPI server for the chess interpretability viewer."""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from mechinterp.viewer.analysis import Intervention, LoadedModel, analyze, load_checkpoint, neuron_info


class ModelRegistry:
    """Finds checkpoints under runs_dir/<name>/model.pt and keeps the last few loaded."""

    def __init__(self, runs_dir: Path, device: torch.device, capacity: int = 2):
        self.runs_dir = Path(runs_dir)
        self.device = device
        self.capacity = capacity
        self._loaded: OrderedDict[str, LoadedModel] = OrderedDict()
        self._info: dict[Path, tuple[float, dict]] = {}
        self.lock = threading.Lock()  # one forward pass at a time: hooks live on shared modules

    def _path(self, name: str) -> Path:
        return self.runs_dir / name / "model.pt"

    def list(self) -> list[dict]:
        out = []
        for path in sorted(self.runs_dir.glob("*/model.pt")):
            mtime = path.stat().st_mtime
            cached = self._info.get(path)
            if cached is None or cached[0] != mtime:
                cached = (mtime, self._read_info(path))
                self._info[path] = cached
            out.append(cached[1])
        return out

    @staticmethod
    def _read_info(path: Path) -> dict:
        info = {"name": path.parent.name, "step": None, "d_model": None, "n_layers": None,
                "n_heads": None, "act_frac": None, "final_density": None, "error": None}
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            c = ckpt["config"]
            info.update(step=ckpt["step"], d_model=c["d_model"], n_layers=c["n_layers"],
                        n_heads=c["n_heads"], act_frac=c["act_frac"],
                        final_density=c.get("final_density", 1.0))
        except Exception as e:  # noqa: BLE001 - any unreadable checkpoint is reported, not fatal
            info["error"] = f"{type(e).__name__}: {e}"
        return info

    def get(self, name: str) -> LoadedModel:
        if name in self._loaded:
            self._loaded.move_to_end(name)
            return self._loaded[name]
        path = self._path(name)
        if "/" in name or name.startswith(".") or not path.is_file():
            raise KeyError(name)
        lm = load_checkpoint(path, self.device)
        self._loaded[name] = lm
        while len(self._loaded) > self.capacity:
            self._loaded.popitem(last=False)
        return lm

    def loaded_names(self) -> list[str]:
        return list(self._loaded)


class InterventionIn(BaseModel):
    layer: int
    neuron: int
    scale: float


class AnalyzeIn(BaseModel):
    model: str
    moves: list[str]
    interventions: list[InterventionIn] = []
    top_neurons: int = Field(20, ge=1, le=100)


class NeuronIn(BaseModel):
    model: str
    moves: list[str]
    layer: int
    neuron: int
    interventions: list[InterventionIn] = []


def create_app(runs_dir: Path = Path("runs"), web_dist: Path = Path("web/dist")) -> FastAPI:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    registry = ModelRegistry(runs_dir, device)
    app = FastAPI(title="chess interp viewer")

    def model_or_error(name: str) -> LoadedModel:
        try:
            return registry.get(name)
        except KeyError:
            raise HTTPException(404, f"unknown model {name!r}") from None
        except Exception as e:  # noqa: BLE001
            raise HTTPException(500, f"could not load {name!r}: {type(e).__name__}: {e}") from None

    def interventions(items: list[InterventionIn]) -> list[Intervention]:
        return [Intervention(i.layer, i.neuron, i.scale) for i in items]

    def check_interventions(lm: LoadedModel, items: list[Intervention]) -> None:
        for iv in items:
            if not 0 <= iv.layer < lm.config["n_layers"] or not 0 <= iv.neuron < lm.config["d_mlp"]:
                raise ValueError(f"intervention L{iv.layer}.N{iv.neuron} out of range")

    @app.get("/api/models")
    def models():
        return registry.list()

    @app.post("/api/analyze")
    def analyze_route(body: AnalyzeIn):
        with registry.lock:
            lm = model_or_error(body.model)
            ivs = interventions(body.interventions)
            try:
                check_interventions(lm, ivs)
                return analyze(lm, body.moves, ivs, body.top_neurons)
            except ValueError as e:
                raise HTTPException(400, str(e)) from None

    @app.post("/api/neuron")
    def neuron_route(body: NeuronIn):
        with registry.lock:
            lm = model_or_error(body.model)
            ivs = interventions(body.interventions)
            try:
                check_interventions(lm, ivs)
                return neuron_info(lm, body.moves, body.layer, body.neuron, ivs)
            except ValueError as e:
                raise HTTPException(400, str(e)) from None

    if Path(web_dist).is_dir():
        app.mount("/", StaticFiles(directory=web_dist, html=True), name="web")
    return app


app = create_app()
