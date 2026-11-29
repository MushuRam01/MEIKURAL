"""Bounded real fitting/adapter/geometry/HTTP checks; never the full master campaign."""

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / p) for p in ("AI_system_v3/src", "AI_system_v2/src", "AI_system/src")
]

from meikural_v3.cli import smoke
from meikural_v3.common import config, file_hash, output, save_json
from meikural_v3.engine import Engine
from meikural_v3.geometry import build_geometry
from meikural_v3.reasoning import Tools
from meikural_v3.server import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", required=True)
    args = parser.parse_args()
    assert args.execute
    cfg = config()
    frozen = smoke(cfg)
    adapted = copy.deepcopy(cfg)
    adapted["perception"]["mert_lora"] = {
        "enabled": True,
        "rank": 8,
        "alpha": 16,
        "dropout": 0.05,
        "last_layers": 4,
        "rotary_cache_precision": "float32",
        "encoder_config": "AI_system/configs/encoder.json",
        "encoder_config_sha256": file_hash(ROOT / "AI_system/configs/encoder.json"),
    }
    adapted["warm_start_release"] = {
        "path": str(output(frozen["config"]) / "models"),
        "release_sha256": file_hash(output(frozen["config"]) / "models/release.json"),
    }
    adapted.update(train_window_limit=1, train_assets_per_group=1)
    adapter = smoke(adapted)
    active = adapter["config"]
    index = build_geometry(active)
    engine = Engine(active)
    analysis = engine.saved(adapter["analysis_id"])
    tool = Tools(engine, analysis).call(
        {
            "call_id": "delivery",
            "tool": "inspect_geometry",
            "arguments": {
                "analysis_id": analysis["analysis_id"],
                "start_s": 0,
                "end_s": analysis["duration_s"],
                "view": "trajectory",
            },
        }
    )
    assert tool["status"] == "ok" and tool["data"]["passages"]
    app = create_app(active, engine)
    client = app.test_client()
    headers = {"X-Meikural-Token": app.extensions["v3"]["token"]}
    assert client.get("/").status_code == 200
    assert (
        client.post(
            f"/api/analyses/{analysis['analysis_id']}/inspect",
            json={
                "start_s": 0,
                "end_s": analysis["duration_s"],
                "view": "pca",
                "limit": 3,
            },
            headers=headers,
        ).status_code
        == 200
    )
    for view in ["pca", "dimensions", "spectrogram"]:
        response = client.get(
            f"/api/analyses/{analysis['analysis_id']}/plot?view={view}&start_s=0&end_s={analysis['duration_s']}&x=0&y=1"
        )
        assert response.status_code == 200 and response.data.startswith(b"\x89PNG"), (
            view,
            response.status_code,
        )
    app.extensions["v3"]["pool"].shutdown()
    summary = {
        "scope": "Bounded fitting/reload/inference/geometry/HTTP mechanics, not accuracy or generalisation",
        "frozen": {
            k: frozen[k]
            for k in (
                "version",
                "schema_valid",
                "model_parameters",
                "fit_groups",
                "selection_groups",
            )
        },
        "adapter": {
            k: adapter[k]
            for k in (
                "version",
                "schema_valid",
                "model_parameters",
                "fit_groups",
                "selection_groups",
            )
        },
        "configs": [
            frozen["config"]["artifact_root"] + "/config.json",
            active["artifact_root"] + "/config.json",
        ],
        "analysis_id": analysis["analysis_id"],
        "geometry_rows": len(index["rows"]),
        "plot_views": ["pca", "dimensions", "spectrogram"],
        "trajectory_passages": tool["data"]["total_passages"],
        "http": "passed",
    }
    save_json(output(cfg) / "verification/bounded_delivery.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
