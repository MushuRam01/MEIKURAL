"""One raw-audio entry point: classifier, references, timeline and typed evidence."""

import importlib.metadata
import json
import tempfile
from pathlib import Path

import numpy as np
from ragsense.audio.stream import count_samples, windows
from ragsense.common import ROOT, digest, file_hash, read_rows, save_json
from ragsense.evaluation.handpicked import external_chunks, frozen_index
from ragsense.features.cache import FeatureCache, extraction_code_hashes
from ragsense.features.catalog import Catalog, load_settings
from ragsense.inference.temporal import timeline
from ragsense.models.calibration import decide
from ragsense.models.calibration import load as load_calibration
from ragsense.models.head import Head
from ragsense.music.melody import analyse as analyse_melody
from ragsense.music.phrases import match_analysis
from ragsense.retrieval.query import search_many
from ragsense.runtime import output


class Engine:
    def __init__(self, cfg, experiment=None, model_base=None):
        self.cfg = cfg
        self.experiment = experiment or cfg["experiment"]
        self.base = (
            Path(model_base) if model_base is not None else output(cfg, self.experiment)
        )
        self.head = Head(self.base)
        if self.head.manifest.get("experiment", self.base.name) != self.experiment:
            raise ValueError("Model belongs to a different experiment profile")
        self.calibration = load_calibration(
            self.base / "calibration.json", self.base / "model.json"
        )
        if (
            self.calibration.get(
                "decision_settings", self.head.manifest["configuration"]["decision"]
            )
            != cfg["decision"]
        ):
            raise ValueError(
                "Runtime decision settings differ from fitted calibration; create a new version"
            )
        self.settings = load_settings(ROOT / cfg["retrieval_config"])
        self.catalog = Catalog(self.settings)
        self.index, self.choice = frozen_index(self.settings, self.experiment)
        if (
            self.head.manifest["feature_protocol"] != self.settings["feature_protocol"]
            or extraction_code_hashes() != self.catalog.protocol["code"]
        ):
            raise ValueError("Model/extraction protocol mismatch")
        self.encoder = None
        self.extra_episodes = (
            read_rows(self.base / "episodes.jsonl")
            if (self.base / "episodes.jsonl").exists()
            else []
        )
        self._external_cache = None
        self.external = None
        hcfg = json.loads((ROOT / cfg["handpicked_config"]).read_text())
        p = ROOT / hcfg["output_root"] / "protection.json"
        if p.exists():
            self.external = json.loads(p.read_text())
            self.external_cfg = hcfg
        self.by_checksum = {}
        for r in self.catalog.records.values():
            self.by_checksum.setdefault(r["file_checksum"], []).append(r)

    def origin(self, path):
        checksum = file_hash(path)
        matches = self.by_checksum.get(checksum, [])
        external = [
            r
            for r in (self.external or {}).get("assets", [])
            if r["file_checksum"] == checksum
        ]
        protected_folder = hasattr(self, "external_cfg") and Path(
            path
        ).resolve().is_relative_to((ROOT / self.external_cfg["root"]).resolve())
        protected = (
            protected_folder
            or bool(external)
            or any(
                r[self.experiment + "_split"] != "train"
                or r["data_role"] == "evaluation_only"
                or not self.catalog.allowed(r)
                for r in matches
            )
        )
        row = matches[0] if matches else external[0] if external else None
        approved = [r for r in self.extra_episodes if r["file_checksum"] == checksum]
        if approved and not protected:
            return {
                "file_checksum": checksum,
                "known_assets": [],
                "protected": False,
                "learning_eligibility": "existing_training_source",
                "evidence_group": approved[0]["evidence_group"],
                "parent_recording_id": None,
            }
        return {
            "file_checksum": checksum,
            "known_assets": [r["inventory_id"] for r in matches + external],
            "protected": protected,
            "learning_eligibility": "protected_evaluation_or_quarantined"
            if protected
            else "existing_training_source"
            if matches
            else "duplicate_audit_required",
            "evidence_group": row.get("leakage_group", row.get("evidence_group"))
            if row
            else "unregistered-" + checksum[:24],
            "parent_recording_id": row.get("parent_recording_id") if row else None,
        }

    def features(self, path, origin, progress):
        matches = self.by_checksum.get(origin["file_checksum"], [])
        if matches:
            asset = matches[0]["inventory_id"]
            rows = [r for r in self.catalog.chunks if r["inventory_id"] == asset]
            vectors = []
            items = []
            for i, row in enumerate(rows):
                z, info = self.catalog.read(row)
                vectors.append(z)
                items.append(
                    dict(row, status=info["status"], reason=info.get("reason"))
                )
                if i % 50 == 0:
                    progress(f"Cached features {i + 1}/{len(rows)}")
            return vectors, items, "existing_corpus_cache"
        external = [
            r
            for r in (self.external or {}).get("assets", [])
            if r["file_checksum"] == origin["file_checksum"]
        ]
        if external:
            if self._external_cache is None:
                self._external_cache = FeatureCache(
                    ROOT
                    / self.external_cfg["output_root"]
                    / "features"
                    / self.settings["feature_protocol"],
                    self.catalog.protocol,
                    0,
                    50,
                )
            rows = external_chunks([external[0]], self.catalog.pipeline)
            vectors = []
            items = []
            for row in rows:
                info = self._external_cache.get(row, validate_arrays=False)
                if info is None:
                    break
                if info["status"] == "ok":
                    key = info["cache_key"]
                    with np.load(
                        self._external_cache.root / key[:2] / key / "features.npz",
                        allow_pickle=False,
                    ) as data:
                        z = data["summary"]
                else:
                    z = None
                vectors.append(z)
                items.append(
                    dict(row, status=info["status"], reason=info.get("reason"))
                )
            if len(items) == len(rows):
                return vectors, items, "existing_external_evaluation_cache"
        # Arbitrary new audio retains one bounded waveform window, not a whole recording.
        sr = self.catalog.pipeline["sample_rate"]
        total = count_samples(path, sr)
        items = []
        vectors = []
        if total < self.catalog.protocol["encoder_config"]["minimum_samples"]:
            return (
                [None],
                [
                    {
                        "start_s": 0.0,
                        "end_s": total / sr,
                        "valid_duration_s": total / sr,
                        "status": "insufficient_audio",
                        "reason": "Below encoder minimum",
                    }
                ],
                "below_encoder_minimum",
            )
        if self.encoder is None:
            import torch
            from ragsense.encoders.mert import FrozenMERT

            torch.set_num_threads(self.cfg["cpu_threads"])

            encoder_settings = dict(
                self.catalog.protocol["encoder_config"], device=self.cfg["device"]
            )
            with tempfile.TemporaryDirectory() as temporary:
                path_config = Path(temporary) / "encoder.json"
                save_json(path_config, encoder_settings)
                self.encoder = FrozenMERT(path_config)
        width = round(sr * self.catalog.pipeline["window_seconds"])
        stride = round(sr * self.catalog.pipeline["stride_seconds"])
        for start, audio in windows(path, sr, total, width, stride):
            row = {
                "start_s": start / sr,
                "end_s": (start + len(audio)) / sr,
                "valid_duration_s": len(audio) / sr,
                "status": "ok",
            }
            try:
                z = self.encoder.encode(audio, sr)["summary"]
            except ValueError as e:
                if not str(e).startswith("insufficient_audio:"):
                    raise
                z = None
                row.update(status="insufficient_audio", reason=str(e))
            vectors.append(z)
            items.append(row)
            progress(f"Encoded {row['end_s']:.0f}/{total / sr:.0f}s")
        return vectors, items, "raw_audio_encoder"

    def analyse(self, path, melody=False, progress=None, persist=True):
        progress = progress or (lambda message: None)
        path = Path(path).expanduser().resolve()
        if not path.is_file() or path.suffix.lower() not in {
            ".mp3",
            ".wav",
            ".flac",
            ".m4a",
            ".mp4",
            ".ogg",
            ".opus",
            ".aac",
            ".wma",
        }:
            raise ValueError("Choose a supported local audio file")
        origin = self.origin(path)
        progress("Loading/encoding audio features")
        vectors, items, source = self.features(path, origin, progress)
        valid = [i for i, z in enumerate(vectors) if z is not None]
        selected = (
            np.stack([vectors[i] for i in valid])
            if valid
            else np.empty((0, len(self.head.arrays["mean"])), np.float32)
        )
        if valid:
            scores = self.head.scores(selected, self.calibration["temperature"])
            similarity = self.head.nearest_centroid_similarity(selected)
            retrieved = search_many(
                self.index,
                selected,
                [origin] * len(valid),
                self.choice["k"],
                self.settings["query_batch_size"],
            )
            for vector, neighbours in zip(selected, retrieved, strict=True):
                extra = [
                    dict(
                        r,
                        cosine=float(
                            vector @ np.asarray(r["summary"], dtype=np.float32)
                        ),
                        inventory_id="feedback-" + r["feedback_id"],
                        parent_recording_id=r["evidence_group"],
                        label_raw=r["label_name"],
                        source_dataset="approved_user_feedback",
                    )
                    for r in self.extra_episodes
                    if r["file_checksum"] != origin["file_checksum"]
                    and r["evidence_group"] != origin["evidence_group"]
                ]
                candidates = sorted(
                    neighbours["references"] + extra, key=lambda r: -r["cosine"]
                )
                seen = set()
                merged = []
                for candidate in candidates:
                    if candidate["evidence_group"] in seen:
                        continue
                    seen.add(candidate["evidence_group"])
                    merged.append(
                        {k: v for k, v in candidate.items() if k != "summary"}
                    )
                    if len(merged) >= self.choice["k"]:
                        break
                neighbours["references"] = merged
        windows_out = []
        cursor = 0
        for i, item in enumerate(items):
            row = {
                k: item[k] for k in ["start_s", "end_s", "valid_duration_s", "status"]
            }
            if vectors[i] is None:
                row.update(
                    scores=None, ranking=[], references=[], reason=item.get("reason")
                )
            else:
                row.update(
                    scores=scores[cursor].tolist(),
                    ranking=self.head.ranking(scores[cursor]),
                    references=retrieved[cursor]["references"],
                    decision=decide(
                        scores[cursor],
                        similarity[cursor],
                        self.head,
                        self.calibration,
                        self.cfg["decision"],
                    ),
                )
                cursor += 1
            windows_out.append(row)
        dt = self.cfg["decision"]
        time_rows = timeline(
            windows_out,
            self.head.labels,
            dt["timeline_seconds"],
            dt["minimum_state_seconds"],
            dt["switch_penalty"],
        )
        for row in time_rows:
            if row["scores"] is not None:
                contributing = [
                    w
                    for w in windows_out
                    if w["scores"] is not None
                    and min(w["end_s"], row["end_s"])
                    > max(w["start_s"], row["start_s"])
                ]
                distance = float(
                    np.mean(
                        [w["decision"]["centroid_similarity"] for w in contributing]
                    )
                )
                row["decision"] = decide(
                    row["scores"], distance, self.head, self.calibration, dt
                )
                row["state"] = row["decision"]["state"]
                row["ranking"] = self.head.ranking(row["scores"], 3)
                if row["state"] != "supported_model_hypothesis":
                    row["temporal_label_interpretation"] = (
                        "Decoder suggestion only; abstention is preserved"
                    )
        duration = max((w["end_s"] for w in windows_out), default=0.0)
        if valid:
            lengths = np.array(
                [w["valid_duration_s"] for w in windows_out if w["scores"] is not None]
            )
            overall = np.average(scores, axis=0, weights=lengths)
            decision = decide(
                overall,
                float(np.average(similarity, weights=lengths)),
                self.head,
                self.calibration,
                dt,
            )
            ranking = self.head.ranking(overall, len(self.head.labels))
        else:
            decision = {
                "state": "insufficient_audio",
                "calibrated_confidence": None,
                "reasons": ["No usable encoder windows"],
            }
            ranking = []
        unaccepted = sum(
            r["end_s"] - r["start_s"]
            for r in time_rows
            if r["state"] != "supported_model_hypothesis"
        )
        result = {
            "schema_version": "meikural-evidence-1",
            "audio_path": str(path),
            "input_identity": origin,
            "duration_s": duration,
            "feature_source": source,
            "feature_protocol": self.settings["feature_protocol"],
            "experiment": self.experiment,
            "model_version": self.head.manifest["configuration"]["version"],
            "model_sha256": file_hash(self.base / "model.json"),
            "calibration": self.calibration,
            "class_labels": self.head.names,
            "ordered_class_labels": self.head.labels,
            "ranking": ranking,
            "decision": decision,
            "windows": windows_out,
            "timeline": time_rows,
            "usable_windows": len(valid),
            "failed_windows": len(items) - len(valid),
            "unresolved_duration_s": unaccepted,
            "melody": None,
            "phrase_matches": [],
            "prediction_uses_ground_truth": False,
            "score_meaning": "Comparative trained-model scores; calibrated confidence remains null; no universal unknown guarantee",
            "limitations": [
                "Whole-performance weak labels and sparse independent class support",
                "HF performer identities unresolved",
                "Temporal decoding is a duration-constrained baseline, not learned raag grammar",
                "No validated mixed-raag/film-song or named pakad detector",
            ],
        }
        runtime_protocol = self.catalog.protocol
        if source == "raw_audio_encoder":
            runtime_protocol = dict(
                runtime_protocol,
                encoder_config=self.encoder.cfg,
                device=self.encoder.device,
                versions={
                    p: importlib.metadata.version(p)
                    for p in self.catalog.protocol["versions"]
                },
            )
        result["runtime_feature_protocol"] = digest(runtime_protocol)
        result["runtime_matches_training_protocol"] = (
            result["runtime_feature_protocol"] == self.settings["feature_protocol"]
        )
        if not result["runtime_matches_training_protocol"]:
            result["limitations"].append(
                "Actual encoder runtime differs from training protocol; CPU inference is allowed but confidence/generalisation is not certified"
            )
        if not origin["known_assets"]:
            result["limitations"].append(
                "Unregistered audio duplicate status unverified; references may contain the same performance"
            )
        if melody:
            progress("Extracting experimental musical evidence")
            musical, folder = analyse_melody(
                path,
                self.cfg["melody"],
                ROOT / self.cfg["output_root"] / "melody",
                progress,
            )
            result["melody"] = dict(musical, contour_path=str(folder / "contour.npz"))
            result["phrase_matches"] = match_analysis(
                musical,
                folder / "contour.npz",
                ROOT / self.cfg["output_root"] / "phrase_library",
                self.cfg["melody"],
            )
        lead = ranking[0]["name"] if ranking else "none"
        result["explanation"] = {
            "type": "deterministic_evidence_template",
            "text": f"Leading trained-model candidate: {lead}. Decision: {decision['state']}. Reason: {'; '.join(decision['reasons'])}. {len(valid)} usable windows; {len(items) - len(valid)} failed. Scores and retrieved passages are supporting model evidence, not verified musical identity. Unresolved timeline: {unaccepted:.1f} seconds.",
            "named_musical_claims": [],
        }
        identifier = digest(
            [origin["file_checksum"], result["model_sha256"], melody, digest(self.cfg)]
        )[:24]
        result["id"] = identifier
        if persist:
            folder = ROOT / self.cfg["output_root"] / "analyses"
            folder.mkdir(parents=True, exist_ok=True)
            if valid:
                np.savez_compressed(
                    folder / (identifier + ".features.npz"),
                    summary=selected,
                    start_s=np.array([windows_out[i]["start_s"] for i in valid]),
                    end_s=np.array([windows_out[i]["end_s"] for i in valid]),
                )
                result["learning_features_sha256"] = file_hash(
                    folder / (identifier + ".features.npz")
                )
            save_json(folder / (identifier + ".json"), result)
        return result
