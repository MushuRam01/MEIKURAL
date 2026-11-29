import importlib.util
import json
import sys

import pytest
from meikural_v3.common import ROOT, output, save_json


def entrypoint():
    spec = importlib.util.spec_from_file_location(
        "v3_entrypoint", ROOT / "AI_system_v3/run.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "command,method,extra",
    [
        ("memory", "build_memory", []),
        ("calibrate", "calibrate", []),
        ("evaluate", "evaluate", ["--role", "selection", "--all"]),
    ],
)
def test_evaluation_dispatch_loads_no_inference_engine(
    cfg, tmp_path, monkeypatch, capsys, command, method, extra
):
    from meikural_v3 import engine, evaluation, learning

    module = entrypoint()
    base = output(cfg) / "models"
    effective = dict(cfg, version=cfg["version"] + "_candidate")
    save_json(base / "release.json", {"config": effective})
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    calls = []

    def operation(actual_cfg, *args, **kwargs):
        assert actual_cfg == effective
        calls.append((args, kwargs))
        return {"status": "ok"}

    def forbidden(*args, **kwargs):
        pytest.fail("Do not load a second ensemble through Engine or legacy dispatch")

    monkeypatch.setattr(engine, "Engine", forbidden)
    monkeypatch.setattr(module, "full_main", forbidden)
    monkeypatch.setattr(learning, "active_path", lambda cfg: base)
    monkeypatch.setattr(evaluation, method, operation)
    monkeypatch.setattr(sys, "argv", ["run.py", "--config", str(path), command, *extra])
    module.main()
    assert len(calls) == 1 and json.loads(capsys.readouterr().out)["status"] == "ok"
    if command == "evaluate":
        assert calls[0] == (("selection", base), {"limit": None})


def test_dispatch_keeps_runtime_and_role_guards(cfg, tmp_path, monkeypatch):
    from meikural_v3 import learning

    module = entrypoint()
    base = output(cfg) / "models"
    save_json(base / "release.json", {"config": dict(cfg, device="other")})
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    monkeypatch.setattr(learning, "active_path", lambda cfg: base)
    monkeypatch.setattr(sys, "argv", ["run.py", "--config", str(path), "memory"])
    with pytest.raises(ValueError, match="settings differ"):
        module.main()
    monkeypatch.setattr(sys, "argv", ["run.py", "evaluate", "--role", "final", "--all"])
    with pytest.raises(SystemExit):
        module.main()


def test_offload_keeps_only_called_member_on_gpu_and_restores_loader(monkeypatch):
    import torch
    from meikural_v3 import evaluation, training

    module = entrypoint()
    moves, calls = [], []

    class Model:
        def to(self, device):
            moves.append(device)
            if device == "cuda" and getattr(self, "fail_move", False):
                raise RuntimeError("placement fixture")
            return self

        def cpu(self):
            return self.to("cpu")

        def eval(self):
            return self

        def __call__(self, fail=False):
            if fail:
                raise ValueError("fixture")
            return torch.tensor([1.0, 2.0])

    def load(cfg, base, device):
        calls.append(device)
        return [Model(), Model()], {"identity": "original"}

    monkeypatch.setattr(training, "load", load)
    monkeypatch.setattr(evaluation, "load", load)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    with module.inference_memory():
        models, release = evaluation.load({}, None, "cuda")
        assert calls == ["cpu"] and moves == [] and release["identity"] == "original"
        torch.testing.assert_close(models[0].eval()(), torch.tensor([1.0, 2.0]))
        assert moves == ["cuda", "cpu"]
        with pytest.raises(ValueError, match="fixture"):
            models[1](fail=True)
        assert moves == ["cuda", "cpu", "cuda", "cpu"]
        models[0].model.fail_move = True
        with pytest.raises(RuntimeError, match="placement"):
            models[0]()
        assert moves[-2:] == ["cuda", "cpu"]
    assert training.load is load and evaluation.load is load


def test_cuda_offload_preserves_forward_values():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA placement check")
    module = entrypoint()
    model = torch.nn.Linear(4, 3).eval()
    values = torch.arange(8, dtype=torch.float32, device="cuda").reshape(2, 4)
    with torch.inference_mode():
        expected = model.to("cuda")(values)
        model.cpu()
        proxy = module.OffloadedModel(model, "cuda")
        for _ in range(2):
            result = proxy(values)
            assert (
                result.device.type == "cuda"
                and next(model.parameters()).device.type == "cpu"
            )
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
