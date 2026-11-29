"""Raw audio, train-only neighbours and typed estimates; unsupported tasks stay unavailable."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from meikural_v3.common import digest, file_hash, output, save_json, verified_npz
from meikural_v3.data import Registry
from meikural_v3.features import Features
from meikural_v3.training import load, softmax


class Engine:
    def __init__(self, cfg, base=None):
        if base and (Path(base) / "release.json").exists():
            effective = json.loads((Path(base) / "release.json").read_text())["config"]
            if any(effective.get(k) != v for k, v in cfg.items() if k != "version"):
                raise ValueError("Candidate runtime settings differ from base profile")
            cfg = effective
        self.cfg = cfg
        self.registry = Registry(cfg)
        self.catalog, self.external, self.external_cfg = (
            self.registry.catalog,
            self.registry.external,
            self.registry.external_cfg,
        )
        self.extra_episodes = []
        self.features = Features(cfg, self.registry)
        self.base = Path(base) if base else output(cfg) / "models"
        self.models, self.release = ([], None)
        self.calibration = {"temperature": 1.0}
        if (self.base / "COMPLETE").exists():
            self.models, self.release = load(
                cfg, self.base, cfg.get("evaluation_device", "cpu")
            )
            self.registry.labels = list(self.release["labels"])
            self.registry.names.update(self.release["names"])
            calibration_path = self.base / "calibration.json"
            if calibration_path.exists():
                self.calibration = json.loads(calibration_path.read_text())
                if self.calibration["release_identity"] != self.release["identity"]:
                    raise ValueError("Calibration belongs to another release")
            if (
                self.release["feature_protocol"] != self.features.protocol
                or self.release["registry_identity"] != self.registry.identity
            ):
                raise ValueError("Release data/feature identity drift")
        self.memory = None
        if self.release and (self.base / "memory.json").exists():
            self.memory = json.loads((self.base / "memory.json").read_text())
            if self.memory["release_identity"] != self.release["identity"] or any(
                r["role"] != "fit" or r["group"] not in self.release["fit_groups"]
                for r in self.memory["rows"]
            ):
                raise ValueError("Invalid reference eligibility")
            self.memory_vectors = verified_npz(
                self.base / "memory.npz", self.memory["payload_sha256"]
            )["embeddings"]
        self.policy, self.policy_audit = None, None
        policy_path, audit_path = (
            self.base / "policy.json",
            self.base / "policy_audit.json",
        )
        if self.release and policy_path.exists():
            policy = json.loads(policy_path.read_text())
            detector_path = output(cfg) / "novelty/detector.json"
            identity = {
                "release": self.release["identity"],
                "calibration": digest(self.calibration),
                "memory": digest(self.memory),
                "detector": file_hash(detector_path)
                if detector_path.exists()
                else None,
            }
            if policy["identity"] != identity:
                raise ValueError("Decision policy dependencies changed")
            self.policy = policy
            if audit_path.exists():
                audit = json.loads(audit_path.read_text())
                if audit["identity"] != identity or audit["policy_sha256"] != file_hash(
                    policy_path
                ):
                    raise ValueError("Decision audit belongs to another policy")
                self.policy_audit = audit
        self.task_audit = None
        task_audit_path = self.base / "task_audit.json"
        if self.release and task_audit_path.exists():
            self.task_audit = json.loads(task_audit_path.read_text())
            if self.task_audit["release_identity"] != self.release[
                "identity"
            ] or self.task_audit["annotation_sha256"] != cfg.get(
                "reviewed_annotations_sha256"
            ):
                raise ValueError(
                    "Task audit belongs to another release/annotation version"
                )
        for row in (self.release or {}).get("extra_rows", []):
            if file_hash(row["source_path"]) != row["file_checksum"]:
                raise ValueError("Learned source changed")
            self.registry.by_id[row["inventory_id"]] = row
            self.extra_episodes.append(row)

    def origin(self, path):
        return self.registry.origin(path)

    def state(self):
        from meikural_v3.local_llm import llm_health

        return {
            "version": self.cfg["version"],
            "model_ready": self.release is not None,
            "smoke_model": bool(self.release and self.release["smoke"]),
            "classes": len(self.release["labels"])
            if self.release
            else len(self.registry.labels),
            "task_support": dict(
                self.release["task_support"],
                named_roles_validated=(self.task_audit or {}).get(
                    "named_roles_validated", {}
                ),
            )
            if self.release
            else {},
            "llm_enabled": self.cfg["llm_enabled"],
            "llm_service": llm_health(self.cfg)
            if self.cfg["llm_enabled"]
            else {"status": "disabled"},
            "accepted_identity_enabled": bool(
                self.policy_audit and self.policy_audit["acceptance_enabled"]
            ),
            "registry": self.registry.summary(),
        }

    def analyse(self, path, progress=None):
        progress = progress or (lambda text: None)
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise ValueError("Audio not found")
        identity = self.origin(path)
        progress("Preparing aligned evidence")
        receipt = self.features.prepare(path, progress=progress)
        # Stage contexts individually so a long upload does not occupy GPU memory twice.
        self.features.encoder = None
        windows, meta = self.features.load(receipt, "cpu", audio_path=path)
        novelty_path = output(self.cfg) / "novelty/detector.json"
        novelty_signature = file_hash(novelty_path) if novelty_path.exists() else None
        identifier = digest(
            [
                identity["file_checksum"],
                self.release["identity"] if self.release else "not_trained",
                self.features.protocol,
                self.calibration,
                identity["protected"],
                digest(self.memory),
                novelty_signature,
                digest(self.policy),
                digest(self.policy_audit),
                digest(self.task_audit),
            ]
        )[:24]
        release_id = self.release["identity"] if self.release else "not_trained"
        result = {
            "schema_version": "v3.analysis.0.1",
            "synthetic": False,
            "analysis_id": identifier,
            "release_id": release_id,
            "input_sha256": identity["file_checksum"],
            "duration_s": meta["duration_s"],
            "protected": identity["protected"],
            "permissions": {
                "fit": False,
                "reference_memory": False,
                "discovery_memory": False,
            },
            "decision": {
                "state": "insufficient_evidence",
                "accepted_identity": None,
                "calibrated_confidence": None,
                "calibration_scope": None,
                "reasons": [
                    "V3 has no trained release"
                    if not self.models
                    else "No independent policy-validation/release-audit support"
                ],
            },
            "ranking": [],
            "segments": [],
            "evidence": [],
            "explanation": {
                "summary": "Model not trained. Acoustic estimates are experimental.",
                "claims": [],
                "limitations": [
                    "Task estimates require reviewed supervision and their recorded audit scope",
                    "No validated unknown-raag decision policy",
                    "Nominal encoder timestamps; receptive-field centres unverified",
                ],
                "next_action": "defer",
            },
        }
        quality_id = identifier + ":coverage"
        result["evidence"].append(
            {
                "id": quality_id,
                "claim_type": "measured",
                "measurement": "Usable nominal encoder time coverage",
                "span": {"start_s": 0, "end_s": meta["duration_s"]},
                "value": float(sum(int(w["valid"].sum()) for w in windows)),
                "units": "overlapping_valid_frames",
                "source_id": identifier,
                "release_id": release_id,
                "quality": "automatic",
            }
        )
        embedding, novelty, contexts = None, None, []
        if self.models:
            progress("Scoring hierarchical V3 models")
            with torch.inference_mode():
                outputs = [model(windows, progress) for model in self.models]
            logits = np.asarray([r["logits"].float().cpu().numpy() for r in outputs])
            scores = softmax(logits.mean(0) / self.calibration["temperature"])
            order = np.argsort(-scores, kind="stable")
            support_groups = defaultdict(set)
            for row in self.registry.rows + self.release.get("extra_rows", []):
                if row["evidence_group"] in self.release["fit_groups"]:
                    support_groups[row["label_id"]].add(row["evidence_group"])
            support = {label: len(parents) for label, parents in support_groups.items()}
            result["ranking"] = [
                {
                    "concept_id": self.release["labels"][i],
                    "display_name": self.release["names"][self.release["labels"][i]],
                    "comparative_score": float(scores[i]),
                    "support_tier": "known_provisional",
                    "training_parent_groups": support.get(self.release["labels"][i], 0),
                }
                for i in order
            ]
            result["decision"]["state"] = "known_candidate_unvalidated"
            support_tasks = self.release["task_support"]
            if support_tasks["sections"] or support_tasks["roles"]:
                times = outputs[0]["time_s"].float().cpu().numpy()
                section_logits = np.mean(
                    [r["section_logits"].float().cpu().numpy() for r in outputs], 0
                )
                role_logits = np.mean(
                    [r["role_logits"].float().cpu().numpy() for r in outputs], 0
                )
                for second in np.unique(np.floor(times).astype(int)):
                    keep = (times >= second) & (times < second + 1)
                    span = {
                        "start_s": float(second),
                        "end_s": min(float(second + 1), meta["duration_s"]),
                    }
                    labels = []
                    if support_tasks["sections"]:
                        allowed = support_tasks.get(
                            "trained_section_labels",
                            self.cfg["perception"]["section_labels"],
                        )
                        section_logits[
                            :,
                            [
                                i
                                for i, label in enumerate(
                                    self.cfg["perception"]["section_labels"]
                                )
                                if label not in allowed
                            ],
                        ] = -np.inf
                        labels.append(
                            (
                                "section",
                                self.cfg["perception"]["section_labels"][
                                    int(section_logits[keep].mean(0).argmax())
                                ],
                            )
                        )
                    if support_tasks["roles"]:
                        labels.extend(
                            ("role", label)
                            for i, label in enumerate(
                                self.cfg["perception"]["role_labels"]
                            )
                            if label
                            in support_tasks.get(
                                "trained_role_labels",
                                self.cfg["perception"]["role_labels"][:8],
                            )
                            and (
                                label not in ("theka", "lehra")
                                or (self.task_audit or {})
                                .get("named_roles_validated", {})
                                .get(label, False)
                            )
                            and role_logits[keep, i].mean() > 0
                        )
                    for axis, label in labels:
                        eid = identifier + ":task:" + str(len(result["segments"]))
                        result["evidence"].append(
                            {
                                "id": eid,
                                "claim_type": "model_estimate",
                                "measurement": "Trained but independently unvalidated "
                                + axis,
                                "span": span,
                                "value": label,
                                "units": None,
                                "source_id": identifier,
                                "release_id": release_id,
                                "quality": "automatic",
                            }
                        )
                        result["segments"].append(
                            {
                                "span": span,
                                "axis": axis,
                                "label": label,
                                "status": "automatic",
                                "evidence_ids": [eid],
                            }
                        )
            embedding = outputs[0]["embedding"].float().cpu().numpy()
            embedding /= max(np.linalg.norm(embedding), 1e-12)
            if self.cfg.get("geometry_enabled"):
                from meikural_v3.geometry import descriptors

                contexts = descriptors(self.models[0], windows, progress)
            novelty_meta = output(self.cfg) / "novelty/detector.json"
            if self.memory and novelty_signature is not None:
                from scipy.special import expit

                from meikural_v3.world import novelty_features

                if file_hash(novelty_meta) != novelty_signature:
                    raise ValueError("Novelty detector changed during analysis")
                detector = json.loads(novelty_meta.read_text())
                if (
                    detector["target_release"] == self.release["identity"]
                    and detector["feature_protocol"] == self.features.protocol
                ):
                    arrays = verified_npz(
                        novelty_meta.with_suffix(".npz"), detector["payload_sha256"]
                    )
                    references = [
                        r
                        for r in self.memory["rows"]
                        if r["group"] != identity["evidence_group"]
                        and r["checksum"] != identity["file_checksum"]
                    ]
                    if references:
                        row = {
                            "embedding": embedding,
                            "logits": logits.mean(0),
                            "disagreement": float(
                                np.mean(
                                    (softmax(logits) - softmax(logits).mean(0)) ** 2
                                )
                            ),
                        }
                        x = novelty_features(row, references)
                        novelty = float(
                            expit(
                                ((x - arrays["mean"]) / arrays["scale"])
                                @ arrays["weight"]
                                + arrays["bias"]
                            )
                        )
                        result["evidence"].append(
                            {
                                "id": identifier + ":novelty",
                                "claim_type": "model_estimate",
                                "measurement": "Cross-fitted novelty ranking; not a new-raag probability or accepted unknown decision",
                                "span": None,
                                "value": novelty,
                                "units": "novelty_ranking",
                                "source_id": identifier,
                                "release_id": release_id,
                                "quality": "automatic",
                            }
                        )
            if self.memory:
                neighbours = self.memory_vectors @ embedding
                for i in np.argsort(-neighbours, kind="stable"):
                    row = self.memory["rows"][i]
                    if (
                        row["checksum"] == identity["file_checksum"]
                        or row["group"] == identity["evidence_group"]
                    ):
                        continue
                    source = self.registry.by_id[row["asset_id"]]
                    result["evidence"].append(
                        {
                            "id": identifier + ":ref:" + str(i),
                            "claim_type": "model_estimate",
                            "measurement": "Training neighbour; excludes known query identities; not musical proof",
                            "span": None,
                            "value": float(neighbours[i]),
                            "units": "cosine",
                            "source_id": source["inventory_id"],
                            "release_id": release_id,
                            "quality": "automatic",
                        }
                    )
                    if len(result["evidence"]) >= 6:
                        break
            from meikural_v3.policy import decision

            result["decision"] = decision(
                result["ranking"], novelty, self.policy, self.policy_audit
            )
            result["explanation"]["summary"] = (
                f"Leading V3 candidate: {result['ranking'][0]['display_name']}. Decision: {result['decision']['state']}."
            )
        result["explanation"]["claims"] = [
            {
                "text": "The analysis has usable encoder frames; their count includes context overlap.",
                "claim_type": "measured",
                "evidence_ids": [quality_id],
            }
        ]
        scope = "evaluation_nonlearning" if identity["protected"] else "observations"
        folder = output(self.cfg) / "analyses" / scope
        save_json(folder / (identifier + ".json"), result)
        save_json(
            folder / (identifier + ".private.json"),
            {
                "path": str(path),
                "origin": identity,
                "receipt": receipt,
                "scope": scope,
                "embedding": embedding.tolist() if embedding is not None else None,
                "contexts": contexts,
                "feature_protocol": self.features.protocol,
            },
        )
        return result

    def saved(self, identifier, private=False):
        if len(identifier) != 24 or any(
            c not in "0123456789abcdef" for c in identifier
        ):
            raise ValueError("Unknown analysis")
        suffix = ".private.json" if private else ".json"
        for scope in ("evaluation_nonlearning", "observations"):
            path = output(self.cfg) / "analyses" / scope / (identifier + suffix)
            if path.exists():
                return json.loads(path.read_text())
        raise ValueError("Unknown analysis")
