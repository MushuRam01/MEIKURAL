"""Raw audio in; predictions, explicit uncertainty and traceable evidence out."""

import json
from pathlib import Path

import numpy as np
from meikural_v2.common import (
    ROOT,
    digest,
    feature_protocol,
    file_hash,
    output,
    read_rows,
    save_json,
)
from meikural_v2.features import extract
from meikural_v2.model import Model
from meikural_v2.scoring import duration_weights
from meikural_v2.train import inputs
from ragsense.features.catalog import Catalog, load_settings
from ragsense.inference.engine import Engine as PreviousEngine


def decision(scores, release, cfg):
    calibration = release["calibration"]
    labels = release.get("labels", [])
    winner = labels[int(np.argmax(scores))] if labels else None
    training_support = calibration.get("class_training_support", {}).get(winner, 0)
    calibration_support = calibration.get("class_calibration_support", {}).get(
        winner, 0
    )
    eligible = np.flatnonzero(
        1 - np.asarray(scores) <= calibration["conformal_quantile"] + 1e-12
    ).tolist()
    status = (
        "ambiguous"
        if len(eligible) > 1
        else "unmatched"
        if not eligible
        else "candidate_requires_validation"
    )
    # A small development calibration set is not independent evidence of reliable deployment precision.
    if calibration["groups"] < cfg["reliability"]["minimum_calibration_groups"]:
        status = "insufficient_calibration"
    floor = calibration.get("ood_score_floor")
    if floor is not None and max(scores) < floor:
        status = "unmatched_to_current_model"
    accepted = None
    if labels and training_support < cfg["training"]["minimum_parent_support"]:
        status = "insufficient_independent_training_support"
    elif (
        labels
        and calibration_support < cfg["reliability"]["minimum_class_calibration_groups"]
    ):
        status = "insufficient_class_calibration"
    elif labels and len(eligible) == 1 and status == "candidate_requires_validation":
        count = calibration.get("predicted_class_groups", {}).get(winner, 0)
        lower = calibration.get("class_precision_lower_bound", {}).get(winner, 0)
        if (
            count >= cfg["reliability"]["minimum_accepted_groups"]
            and lower >= cfg["reliability"]["minimum_precision_lower_bound"]
        ):
            status = "supported_model_hypothesis"
            accepted = winner
    return {
        "status": status,
        "candidate_set_indices": eligible,
        "accepted_identity": accepted,
        "leading_class_training_groups": training_support,
        "leading_class_calibration_groups": calibration_support,
        "interpretation": "Comparative candidates, not a verified identity; deployment precision has not been independently established",
    }


class Engine:
    origin = PreviousEngine.origin
    features = PreviousEngine.features

    def __init__(self, cfg, model_root=None):
        self.cfg = dict(cfg, cpu_threads=8)
        self.base = Path(model_root) if model_root else output(cfg) / "models"
        marker = json.loads((self.base / "COMPLETE").read_text())
        for name, key in [
            ("release.json", "release_sha256"),
            ("reference.npz", "reference_sha256"),
            ("reference.jsonl", "rows_sha256"),
        ]:
            if file_hash(self.base / name) != marker[key]:
                raise ValueError("Release artifact checksum mismatch: " + name)
        self.release = json.loads((self.base / "release.json").read_text())
        self.model = Model(ROOT / self.release["model_path"])
        if (
            file_hash(ROOT / self.release["model_path"] / "model.json")
            != marker["model_sha256"]
        ):
            raise ValueError("Model metadata drift")
        if self.release["feature_protocol"] != feature_protocol(cfg):
            raise ValueError(
                "Feature code/config drift: version and rebuild explicitly"
            )
        self.settings = load_settings(ROOT / cfg["retrieval_config"])
        self.catalog = Catalog(self.settings)
        self.external_cfg = json.loads(
            (ROOT / "AI_system/configs/handpicked_v2.json").read_text()
        )
        self.external = json.loads(
            (ROOT / self.external_cfg["output_root"] / "protection.json").read_text()
        )
        self.experiment = "combined"
        self.encoder = None
        self._external_cache = None
        self.extra_episodes = []
        self.by_checksum = {}
        for r in self.catalog.records.values():
            self.by_checksum.setdefault(r["file_checksum"], []).append(r)
        self.references = read_rows(self.base / "reference.jsonl")
        with np.load(self.base / "reference.npz", allow_pickle=False) as f:
            self.refX = f["X"]
            self.refM = f["M"]
        self.refZ = self.model.transform(
            inputs(self.model.meta["kind"], self.refX, self.refM)
        )
        self.refZ /= np.maximum(np.linalg.norm(self.refZ, axis=1, keepdims=True), 1e-12)
        episode_file = self.base / "episodes.jsonl"
        if episode_file.exists():
            if file_hash(episode_file) != marker.get("episodes_sha256"):
                raise ValueError("Learning episode provenance changed")
            self.extra_episodes = read_rows(episode_file)

    def analyse(self, path, progress=None):
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise ValueError("Audio file not found")
        progress = progress or (lambda message: None)
        identity = self.origin(path)
        data, meta = extract(path, self.cfg, progress)
        X = data["X"]
        M = np.zeros((len(X), 4096), np.float32)
        if len(X) and self.model.meta["kind"] == "fusion_mlp":
            vectors, items, _mode = self.features(path, identity, progress)
            by = {round(r["start_s"], 2): z for r, z in zip(items, vectors)}
            for i, start in enumerate(data["start_s"]):
                z = by.get(round(float(start), 2))
                if z is None:
                    raise ValueError("Missing matching pretrained feature window")
                M[i] = z
        features = inputs(self.model.meta["kind"], X, M)
        identifier = digest(
            [
                identity["file_checksum"],
                self.model.meta["weights_sha256"],
                feature_protocol(self.cfg),
                file_hash(__file__),
                self.cfg["reliability"],
            ]
        )[:24]
        result = {
            "id": identifier,
            "audio_path": str(path),
            "file_checksum": identity["file_checksum"],
            "input_identity": identity,
            "duration_s": meta["duration_s"],
            "model_version": self.cfg["version"],
            "model_kind": self.model.meta["kind"],
            "model_sha256": self.model.meta["weights_sha256"],
            "feature_protocol": meta["protocol"],
            "tonic": {
                "hz": meta["tonic_hz"],
                "agreement": meta["tonic_agreement"],
                "status": "automatic estimate; octave-folded; not expert-verified",
            },
            "usable_windows": len(X),
            "failed_windows": meta["window_failures"],
            "ranking": [],
            "windows": [],
            "labels": self.model.labels,
            "references": [],
            "feature_evidence": [],
            "protected_for_learning": identity["protected"],
        }
        if len(X):
            scores = self.model.scores(features)
            w = duration_weights(data["start_s"], data["end_s"])
            aggregate = np.average(scores, axis=0, weights=w)
            order = np.argsort(-aggregate, kind="stable")
            result["ranking"] = [
                {
                    "label_id": self.model.labels[i],
                    "raag": self.model.names[self.model.labels[i]],
                    "score": float(aggregate[i]),
                }
                for i in order
            ]
            result["decision"] = decision(
                aggregate, dict(self.release, labels=self.model.labels), self.cfg
            )
            for i, (start, end) in enumerate(zip(data["start_s"], data["end_s"])):
                result["windows"].append(
                    {
                        "start_s": float(start),
                        "end_s": float(end),
                        "scores": scores[i].tolist(),
                        "top_raag": self.model.names[
                            self.model.labels[int(scores[i].argmax())]
                        ],
                    }
                )
            q = self.model.transform(np.average(features, axis=0, weights=w)[None])[0]
            q /= max(np.linalg.norm(q), 1e-12)
            similarities = self.refZ @ q
            seen = set()
            excluded = identity["evidence_group"]
            for i in np.argsort(-similarities):
                r = self.references[i]
                group = r["evidence_group"]
                if (
                    group == excluded
                    or group in seen
                    or r["file_checksum"] == identity["file_checksum"]
                ):
                    continue
                seen.add(group)
                result["references"].append(
                    {
                        "index": int(i),
                        "raag": self.model.names[r["label_id"]],
                        "similarity": float(similarities[i]),
                        "start_s": r["start_s"],
                        "end_s": r["end_s"],
                        "title": Path(r["source_path"]).name,
                        "evidence_group": group,
                    }
                )
                if len(seen) == 5:
                    break
            winner = int(order[0])
            baseline = float(aggregate[winner])
            for name, lo, hi in [
                ("Pitch occupancy", 0, 60),
                ("Time-delayed pitch movement", 60, 636),
                ("Local melodic intervals", 636, 685),
                ("Direction and stability", 685, 721),
                ("Voicing quality", 721, 724),
                ("Pretrained audio representation", 724, features.shape[1]),
            ]:
                if lo >= hi:
                    continue
                ablated = features.copy()
                ablated[:, lo:hi] = self.model.arrays["mean"][lo:hi]
                value = float(
                    np.average(self.model.scores(ablated), axis=0, weights=w)[winner]
                )
                result["feature_evidence"].append(
                    {
                        "feature": name,
                        "score_change_when_removed": baseline - value,
                        "interpretation": "Model sensitivity to replacing this feature group by its training mean; not causal musical proof",
                    }
                )
            hist = np.average(X[:, :60] ** 2, axis=0, weights=w)
            result["pitch_occupancy"] = hist.tolist()
            result["explanation"] = (
                f"Leading candidate: {result['ranking'][0]['raag']}. Based on {len(X)} usable windows and learned pitch/movement evidence"
                + (
                    " plus pretrained acoustic features."
                    if self.model.meta["kind"] == "fusion_mlp"
                    else "."
                )
                + " The candidate set and reference passages indicate model support, not a verified raag or a named pakad."
            )
        else:
            result["decision"] = {
                "status": "insufficient_audio_evidence",
                "accepted_identity": None,
                "candidate_set_indices": [],
            }
            result["explanation"] = "No usable pitch windows: " + (
                "; ".join(sorted({r["reason"] for r in meta["window_failures"]}))
                or "No melody detected"
            )
        base = output(self.cfg) / "analyses"
        base.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            base / (identifier + ".features.npz"),
            X=X,
            M=M,
            start_s=data["start_s"],
            end_s=data["end_s"],
        )
        result["learning_features_sha256"] = file_hash(
            base / (identifier + ".features.npz")
        )
        save_json(base / (identifier + ".json"), result)
        return result
