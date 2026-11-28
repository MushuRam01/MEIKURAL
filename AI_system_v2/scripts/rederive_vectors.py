"""Explicit numerical-fix migration: reuse verified raw contours, never refit or decode."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "AI_system_v2/src"), str(ROOT / "AI_system/src")]
from meikural_v2.common import config, feature_protocol, file_hash, output, save_json
from meikural_v2.features import vector


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--from-protocol", required=True)
    a = p.parse_args()
    cfg = config()
    old = output(cfg) / "features" / a.from_protocol
    new = output(cfg) / "features" / feature_protocol(cfg)
    if old == new:
        raise ValueError("Protocols must differ")
    new.mkdir(parents=True, exist_ok=True)
    count = 0
    for receipt in old.glob("*.json"):
        meta = json.loads(receipt.read_text())
        source = receipt.with_suffix(".npz")
        if file_hash(source) != meta["payload_sha256"]:
            raise ValueError("Old acoustic contour checksum mismatch")
        with np.load(source, allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}
        data["X"] = (
            np.stack(
                [
                    vector(
                        data["pitch_hz"][(data["time_s"] >= s) & (data["time_s"] < e)],
                        data["time_s"][(data["time_s"] >= s) & (data["time_s"] < e)],
                        meta["tonic_hz"],
                        cfg["features"],
                    )
                    for s, e in zip(data["start_s"], data["end_s"])
                ]
            )
            if len(data["X"])
            else data["X"]
        )
        target = new / source.name
        np.savez_compressed(target, **data)
        meta.update(
            protocol=feature_protocol(cfg),
            payload_sha256=file_hash(target),
            acoustic_contours_reused_from=a.from_protocol,
        )
        save_json(target.with_suffix(".json"), meta)
        count += 1
    preparation = json.loads((output(cfg) / "preparation.json").read_text())
    if preparation["protocol"] != a.from_protocol:
        raise ValueError("Preparation does not belong to source protocol")
    preparation.update(
        protocol=feature_protocol(cfg), acoustic_contours_reused_from=a.from_protocol
    )
    save_json(output(cfg) / "preparation.json", preparation)
    print(
        "Rederived",
        count,
        "verified acoustic caches; new protocol",
        feature_protocol(cfg),
    )


if __name__ == "__main__":
    main()
