"""Read frozen V2 pitch weights in the original environment; write caches only in V4."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "AI_system_v2/src"), str(ROOT / "AI_system/src")]


def main():
    import numpy as np
    from meikural_v2.common import config, feature_protocol, file_hash
    from meikural_v2.features import extract
    from meikural_v2.model import Model
    from meikural_v2.scoring import duration_weights

    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    args = parser.parse_args()
    cfg = config()
    original = ROOT / cfg["artifact_root"] / "models"
    release = json.loads((original / "release.json").read_text())
    marker = json.loads((original / "COMPLETE").read_text())
    if (
        file_hash(original / "release.json") != marker["release_sha256"]
        or feature_protocol(cfg) != release["feature_protocol"]
    ):
        raise ValueError("Historical V2 release/protocol mismatch")
    folder = ROOT / release["model_path"]
    if file_hash(folder / "model.json") != marker["model_sha256"]:
        raise ValueError("Historical V2 metadata changed")
    model = Model(folder)
    if model.meta["kind"] not in ("pitch_mlp", "pitch_ridge"):
        raise ValueError("V2 control is not the compatible pitch-only model")
    data, meta = extract(
        args.audio, dict(cfg, artifact_root="AI_system_v4/artifacts/v2_control")
    )
    if not len(data["X"]):
        raise ValueError("No usable V2 pitch windows")
    score = np.average(
        model.scores(data["X"]),
        axis=0,
        weights=duration_weights(data["start_s"], data["end_s"]),
    )
    order = np.argsort(-score)[:5]
    print(
        json.dumps(
            {
                "model_version": cfg["version"],
                "weights_sha256": model.meta["weights_sha256"],
                "protocol": meta["protocol"],
                "ranking": [
                    {
                        "label_id": model.labels[i],
                        "label_name": model.names[model.labels[i]],
                        "comparative_score": float(score[i]),
                    }
                    for i in order
                ],
                "scope": "historical control; in-sample overlap possible; not a V4 encoder or calibrated identity",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
