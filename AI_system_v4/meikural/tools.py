"""Allowlisted Pydantic-validated tools; all evidence is computed or explicitly unavailable."""

import itertools
import json
import re
from typing import Annotated

import numpy as np
from pydantic import ConfigDict, Field, create_model

from meikural import acoustics
from meikural.common import (
    ROOT,
    artifacts,
    config,
    digest,
    json_safe,
    models_root,
    safe_id,
    save_json,
)
from meikural.knowledge import Knowledge
from meikural.preprocessing import load_payload
from meikural.spaces import Geometry


def catalogue():
    role = None
    result = {}
    for line in (
        (ROOT / "AI_system_v4/build_guide/MEIKURAL_V4_Implementation.md")
        .read_text()
        .splitlines()
    ):
        if line.startswith("## ") and line[3:] in (
            "Acoustic agent",
            "Knowledge agent",
            "Geometry agent",
            "Master orchestrator",
        ):
            role = line[3:].split()[0].lower()
        match = re.match(r"^\| `(\w+)\((.*?)\)` \| (.*?) \| (P0|P1)", line)
        if not match or match[4] != "P0":
            continue
        name, arguments, description, _ = match.groups()
        fields = {}
        for token in arguments.split(","):
            if not token.strip():
                continue
            key, _, default = token.strip().partition("=")
            kind = str
            if key in ("start", "end"):
                kind = Annotated[float, Field(ge=0, allow_inf_nan=False)]
            elif key in ("k", "bins"):
                kind = Annotated[int, Field(ge=1, le=120)]
            elif key in ("dim_x", "dim_y"):
                kind = Annotated[int, Field(ge=0, le=1023)]
            elif key in ("relative", "all_chunks"):
                kind = bool
            elif key in (
                "raags",
                "evidence_ids",
                "ids",
                "hypotheses",
                "limitations",
                "swaras",
            ):
                kind = list
            elif key in ("interval_a", "interval_b", "interval"):
                kind = Annotated[list[float], Field(min_length=2, max_length=2)]
            elif key in ("arguments", "budget"):
                kind = dict
            else:
                kind = Annotated[str, Field(max_length=4000)]
            if default == "None":
                fields[key] = (kind | None, None)
            else:
                fields[key] = (kind, json.loads(default.lower()) if default else ...)
        model = create_model(
            name + "Args", __config__=ConfigDict(extra="forbid", strict=True), **fields
        )
        result[name] = {"role": role, "description": description, "model": model}
    return result


class Tools:
    def __init__(self, registry):
        self.registry = registry
        self.geo = Geometry(registry)
        self.books = Knowledge()
        self.catalogue = catalogue()
        self.artifact_map = {}
        self.evidence = {}
        self.ledger = None

    def schemas(self, role):
        return [
            {
                "name": name,
                "description": spec["description"],
                "arguments": spec["model"].model_json_schema(),
            }
            for name, spec in self.catalogue.items()
            if spec["role"] == role
            and name not in ("dispatch", "finalise", "stage_correction")
        ]

    def artifact(self, path, kind):
        from meikural.common import file_hash

        path = path.resolve()
        if not path.is_relative_to(artifacts().resolve()):
            raise ValueError("Artifact outside V4 outputs")
        aid = "artifact-" + digest([str(path), file_hash(path)])[:24]
        self.artifact_map[aid] = {
            "artifact_id": aid,
            "path": str(path),
            "kind": kind,
            "sha256": file_hash(path),
        }
        save_json(
            artifacts() / "artifact_registry" / f"{aid}.json", self.artifact_map[aid]
        )
        return aid

    def artifact_info(self, aid):
        from meikural.common import file_hash

        safe_id(aid)
        path = artifacts() / "artifact_registry" / f"{aid}.json"
        info = json.loads(path.read_text())
        p = __import__("pathlib").Path(info["path"]).resolve()
        if (
            not p.is_relative_to(artifacts().resolve())
            or file_hash(p) != info["sha256"]
        ):
            raise ValueError("Artifact changed")
        return info

    def plot(self, key, draw):
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt

        path = (
            artifacts()
            / "plots"
            / (digest([self.registry.state["protocol"], key]) + ".png")
        )
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            fig, ax = plt.subplots(figsize=(10, 3.8))
            draw(ax)
            fig.tight_layout()
            fig.savefig(path, dpi=110)
            plt.close(fig)
        return self.artifact(path, "image")

    def compact(self, value):
        if isinstance(value, np.ndarray):
            from meikural.preprocessing import atomic_npz

            path = (
                artifacts()
                / "arrays"
                / (
                    digest(
                        [
                            value.shape,
                            str(value.dtype),
                            __import__("hashlib").sha256(value.tobytes()).hexdigest(),
                        ]
                    )
                    + ".npz"
                )
            )
            if not path.exists():
                atomic_npz(path, values=value)
            else:
                with np.load(path, allow_pickle=False) as existing:
                    if existing["values"].dtype != value.dtype or not np.array_equal(
                        existing["values"], value, equal_nan=True
                    ):
                        raise ValueError("Measured-array artifact changed")
            return {
                "artifact_id": self.artifact(path, "array"),
                "shape": list(value.shape),
                "preview": json_safe(value.ravel()[:8]),
            }
        if isinstance(value, dict):
            return {k: self.compact(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.compact(v) for v in value]
        return json_safe(value)

    def call(self, name, args, role=None):
        if name not in self.catalogue:
            raise ValueError("Unknown or unimplemented tool")
        spec = self.catalogue[name]
        if role and name == "stage_correction":
            raise ValueError(
                "Staging corrections requires an explicit human UI action; autonomous agents are read-only"
            )
        if role and spec["role"] != role:
            raise ValueError("Tool forbidden for this role")
        args = spec["model"].model_validate(args).model_dump()
        try:
            method = getattr(self, spec["role"])
            value = method(name, **args)
            if isinstance(value, dict) and value.get("status") in (
                "unavailable",
                "insufficient_evidence",
                "needs_user",
            ):
                return self.compact(dict(value, tool=name))
            return {"status": "ok", "tool": name, "measurements": self.compact(value)}
        except FileNotFoundError as error:
            return {"status": "unavailable", "tool": name, "reason": str(error)}

    def acoustic(self, name, **a):
        import librosa

        if name == "compare_contours":
            return self.compare_contours(**a)
        pid = a["pid"]
        row = self.registry.row(pid)
        if name == "audio_info":
            return {
                k: row[k]
                for k in (
                    "performance_id",
                    "duration_seconds",
                    "sample_rate",
                    "audio_sha256",
                )
            }
        if name in ("get_global_tonic", "estimate_tonic"):
            if name == "estimate_tonic":
                if row["duration_seconds"] > 120:
                    try:
                        self.registry.receipt(pid)
                    except FileNotFoundError:
                        return {
                            "status": "unavailable",
                            "reason": "Long recording requires Prepare audio before bounded investigation",
                        }
                self.registry.prepare(pid)
            return self.registry.receipt(pid)[0]["tonic"]
        if name in ("section_candidates", "informative_passages"):
            receipt, folder = self.registry.receipt(pid)
            track = load_payload(
                folder / "contour.npz", receipt["files"]["contour.npz"]
            )
            entries = []
            changes = []
            for chunk in self.registry.chunk_map[pid]:
                keep = (track["time_s"] >= chunk["start_seconds"]) & (
                    track["time_s"] < chunk["end_seconds"]
                )
                valid = track["voiced"][keep]
                confidence = track["confidence"][keep]
                score = (
                    float(valid.mean() * np.mean(confidence[valid]))
                    if valid.any()
                    else 0
                )
                entries.append(
                    {
                        "chunk_id": chunk["chunk_id"],
                        "start_seconds": chunk["start_seconds"],
                        "end_seconds": chunk["end_seconds"],
                        "melody_quality_proxy": score,
                    }
                )
            if name == "informative_passages":
                return {
                    "passages": sorted(
                        entries, key=lambda r: -r["melody_quality_proxy"]
                    )[: a.get("k", 5)],
                    "meaning": "Melody coverage/confidence proxy, not vocal purity",
                }
            scores = np.asarray([r["melody_quality_proxy"] for r in entries])
            delta = np.abs(np.diff(scores))
            threshold = (
                float(
                    np.median(delta)
                    + config()["tools"]["change_mad_multiplier"]
                    * np.median(np.abs(delta - np.median(delta)))
                )
                if len(delta)
                else 0
            )
            for i, v in enumerate(delta):
                if v > threshold:
                    changes.append(dict(entries[i + 1], change=float(v)))
            return {
                "candidates": changes,
                "threshold": threshold,
                "meaning": "Coverage-change heuristic; no section/raag role established",
            }
        start, end = a["start"], a["end"]
        self.registry.interval(pid, start, end)
        if name == "audio_excerpt":
            import soundfile as sf

            audio, sr = self.registry.audio(pid, start, end)
            path = artifacts() / "excerpts" / (digest([pid, start, end]) + ".wav")
            path.parent.mkdir(exist_ok=True)
            sf.write(path, audio, sr)
            return {
                "artifact_id": self.artifact(path, "audio"),
                "kind": "audio",
                "performance_id": pid,
                "interval_seconds": [start, end],
            }
        if name in (
            "waveform",
            "spectrogram",
            "percussion_activity",
            "tempo_estimate",
            "rhythmic_periodicity",
        ):
            audio, sr = self.registry.audio(pid, start, end)
            if name == "waveform":
                return {
                    "artifact_id": self.plot(
                        [name, pid, start, end],
                        lambda ax: (
                            ax.plot(
                                np.arange(0, len(audio), max(1, len(audio) // 3000))
                                / sr
                                + start,
                                audio[:: max(1, len(audio) // 3000)],
                            ),
                            ax.set_xlabel("Seconds"),
                        ),
                    )
                }
            if name == "spectrogram":
                from STFT_trial.src.ver1.preprocessing.features import spectrogram

                relative = a.get("relative", True)
                if relative:
                    tonic = self.registry.receipt(pid)[0]["tonic"]["hz"]
                    if tonic is None:
                        raise FileNotFoundError(
                            "Global Sa unavailable; request absolute spectrogram"
                        )
                    matrix = spectrogram(audio, tonic, self.registry.state["cfg"])
                    axis = "Cents relative to stored Sa"
                    limits = [
                        self.registry.state["cfg"]["spectrogram"]["min_cents"] - 12.5,
                        self.registry.state["cfg"]["spectrogram"]["max_cents_exclusive"]
                        - 12.5,
                    ]
                else:
                    matrix = librosa.amplitude_to_db(
                        np.abs(librosa.stft(audio, n_fft=8192, hop_length=512)),
                        ref=np.max,
                    )
                    axis = "Frequency (Hz)"
                    limits = [0, sr / 2]
                image = self.plot(
                    [name, pid, start, end, relative],
                    lambda ax: (
                        ax.imshow(
                            matrix,
                            origin="lower",
                            aspect="auto",
                            extent=[start, end, *limits],
                        ),
                        ax.set_xlabel("Seconds"),
                        ax.set_ylabel(axis),
                    ),
                )
                return {
                    "artifact_id": image,
                    "relative": relative,
                    "shape": list(matrix.shape),
                }
            measured = acoustics.rhythm(audio, sr)
            return (
                measured
                if name == "percussion_activity"
                else {
                    k: v
                    for k, v in measured.items()
                    if k in ("pulse_candidates", "warning")
                }
            )
        track, receipt = acoustics.pitch(self.registry, pid, start, end)
        valid = track["voiced"] & np.isfinite(track["cents"])
        if name == "lead_melody_quality":
            return acoustics.summary(track)
        if name == "pitch_contour":
            image = self.plot(
                [name, pid, start, end],
                lambda ax: (
                    ax.plot(
                        track["time_s"],
                        np.where(track["voiced"], track["pitch_hz"], np.nan),
                    ),
                    ax.set_xlabel("Seconds"),
                    ax.set_ylabel("Absolute Hz"),
                ),
            )
            return dict(acoustics.summary(track), artifact_id=image, contour=track)
        if name == "swara_sequence":
            return {
                "events": acoustics.events(self.registry, pid, start, end),
                "tonic_hz": receipt["tonic"]["hz"],
            }
        if name == "melodic_direction":
            return acoustics.direction(track)
        if name == "phrase_candidates":
            return {"candidates": acoustics.phrases(track, start, end)}
        if name == "pitch_histogram":
            histogram = np.histogram(
                np.mod(track["cents"][valid], 1200),
                bins=a.get("bins", 120),
                range=(0, 1200),
            )[0]
            return {
                "occupancy": histogram / max(histogram.sum(), 1),
                "valid_frames": int(valid.sum()),
            }
        if name == "register_distribution":
            cents = track["cents"][valid]
            return {
                "lower_fraction": float(np.mean(cents < 0)) if len(cents) else None,
                "middle_fraction": float(np.mean((cents >= 0) & (cents < 1200)))
                if len(cents)
                else None,
                "upper_fraction": float(np.mean(cents >= 1200)) if len(cents) else None,
                "valid_frames": len(cents),
            }
        if name == "note_transitions":
            events = acoustics.events(self.registry, pid, start, end)
            matrix = np.zeros((12, 12), int)
            for x, y in itertools.pairwise(events):
                if 0 <= y["start_seconds"] - x["end_seconds"] < 0.02:
                    matrix[x["pitch_class"], y["pitch_class"]] += 1
            return {
                "counts": matrix,
                "event_count": len(events),
                "status": "unreviewed_note_candidates",
            }
        if name == "match_phrase":
            with self.books.connect() as db:
                rule = db.execute(
                    "SELECT * FROM raag_rules WHERE rule_id=? AND review_status=?",
                    (a["pattern_id"], "reviewed"),
                ).fetchone()
            if not rule or not rule["pattern_json"]:
                return {
                    "status": "unavailable",
                    "reason": "No reviewed machine-readable pattern for this ID",
                }
            pattern = json.loads(rule["pattern_json"])
            _, cents = acoustics.contour_grid(track, start, end)
            if "cents_20hz" not in pattern:
                return {
                    "status": "unavailable",
                    "reason": "Pattern needs reviewed octave-explicit 20-Hz contour",
                }
            return acoustics.dtw(cents, pattern["cents_20hz"])
        if name == "detect_repetition":
            candidates = acoustics.phrases(track, start, end)[
                : config()["tools"]["repetition_candidates"]
            ]
            matches = []
            for x, y in __import__("itertools").combinations(candidates, 2):
                _, u = acoustics.contour_grid(
                    track, x["start_seconds"], x["end_seconds"]
                )
                _, v = acoustics.contour_grid(
                    track, y["start_seconds"], y["end_seconds"]
                )
                distance = acoustics.dtw(u, v)
                if distance["status"] == "ok":
                    matches.append(
                        {
                            "interval_a": [x["start_seconds"], x["end_seconds"]],
                            "interval_b": [y["start_seconds"], y["end_seconds"]],
                            **distance,
                        }
                    )
            return {
                "matches": sorted(matches, key=lambda r: r["mean_absolute_cents_cost"])[
                    :5
                ],
                "candidate_pairs_cap": 66,
                "meaning": "Ranked recurrence candidates, not verified characteristic phrases",
            }
        raise ValueError("Unknown acoustic tool")

    def compare_contours(self, pid_a, interval_a, pid_b, interval_b):
        aa, _ = acoustics.pitch(self.registry, pid_a, *interval_a)
        bb, _ = acoustics.pitch(self.registry, pid_b, *interval_b)
        _, a = acoustics.contour_grid(aa, *interval_a)
        _, b = acoustics.contour_grid(bb, *interval_b)
        image = self.plot(
            ["dtw", pid_a, interval_a, pid_b, interval_b],
            lambda ax: (
                ax.plot(np.arange(len(a)) * 0.05, a, label="A"),
                ax.plot(np.arange(len(b)) * 0.05, b, label="B"),
                ax.legend(),
                ax.set_ylabel("Cents relative to each stored Sa"),
            ),
        )
        return dict(
            acoustics.dtw(a, b),
            interval_a=interval_a,
            interval_b=interval_b,
            artifact_id=image,
        )

    def knowledge(self, name, **a):
        if name == "search_corpus":
            return self.books.search(**a)
        if name == "get_source":
            return self.books.source(a["source_id"])
        if name == "get_page":
            result = self.books.page(a["document_id"])
            if "image_file" in result:
                result["artifact_id"] = self.artifact(
                    __import__("pathlib").Path(result.pop("image_file")), "image"
                )
            return result
        if name == "define_concept":
            result = self.books.structured("concepts", "name", a["concept"])
            return dict(
                result, source_passages=self.books.search(a["concept"])["passages"]
            )
        if name == "list_raags":
            with self.books.connect() as db:
                return {"entries": [dict(r) for r in db.execute("SELECT * FROM raags")]}
        if name == "knowledge_coverage":
            return self.books.coverage(a["raag"])
        if name == "query_relationships":
            result = self.books.structured("relationships", "subject_id", a["concept"])
            if a.get("relation"):
                result["entries"] = [
                    r for r in result["entries"] if r["relation"] == a["relation"]
                ]
            return result
        if name == "compare_raag_rules":
            return {
                "comparisons": [
                    {r: self.books.structured("raag_rules", "raag_id", r)}
                    for r in a["raags"][:10]
                ]
            }
        if name == "get_taal_rules":
            return {
                "status": "unavailable",
                "reason": "No reviewed structured taal/theka entries yet",
                "source_passages": self.books.search(a["taal"])["passages"],
            }
        if name == "find_raags_by_swaras":
            with self.books.connect() as db:
                rules = [
                    dict(r)
                    for r in db.execute(
                        "SELECT * FROM raag_rules WHERE category='swaras' AND review_status='reviewed'"
                    )
                ]
            if not rules:
                return {
                    "status": "unavailable",
                    "reason": "No reviewed swara-set rules; absence alone cannot exclude a raag",
                }
            result = []
            for rule in rules:
                pattern = json.loads(rule["pattern_json"] or "{}")
                notes = set(pattern.get("swaras", []))
                shared = notes & set(a["swaras"])
                result.append(
                    {
                        "raag_id": rule["raag_id"],
                        "rule_id": rule["rule_id"],
                        "shared_swaras": sorted(shared),
                        "matching_count": len(shared),
                    }
                )
            return {
                "candidates": sorted(result, key=lambda r: -r["matching_count"])[:10]
            }
        categories = {
            "get_pakad": {"pakad"},
            "get_aroha_avaroha": {"ascending", "descending", "aroha", "avaroha"},
            "get_chalan": {"chalan"},
            "get_related_raags": {"related_raags", "differentiators"},
        }
        if name == "get_raag_rules" or name in categories:
            result = self.books.structured("raag_rules", "raag_id", a["raag"])
            if name in categories:
                result["entries"] = [
                    r for r in result["entries"] if r["category"] in categories[name]
                ]
            if not result["entries"]:
                result.update(
                    status="unavailable",
                    reason="Requested source-backed structured knowledge is missing; search cited passages",
                )
            return result
        raise ValueError("Unknown knowledge tool")

    def public_row(self, pid):
        row = self.registry.row(pid)
        result = {
            k: row.get(k)
            for k in (
                "performance_id",
                "duration_seconds",
                "sample_rate",
                "parent_group_id",
                "source_dataset",
                "is_excerpt",
                "continuous_parent_available",
            )
        }
        if row["role"] == "fit" and pid != getattr(self, "query_pid", None):
            result.update(
                label_id=row["label_id"],
                label_name=row["label_name"],
                artist_ids=row["artist_ids"],
            )
        return result

    def embedding(self, pid, space, start=None, end=None):
        selected = self.geo.space(space)
        vector, valid = self.geo.encode(pid, space, start, end)
        eid = (
            "embedding-"
            + digest(
                [
                    pid,
                    selected["space_id"],
                    start,
                    end,
                    __import__("hashlib").sha256(vector.tobytes()).hexdigest(),
                ]
            )[:32]
        )
        folder = artifacts() / "query_embeddings"
        folder.mkdir(exist_ok=True)
        from meikural.preprocessing import atomic_npz

        if not (folder / (eid + ".npz")).exists():
            atomic_npz(folder / (eid + ".npz"), vector=vector, valid_blocks=valid)
        result = {
            "embedding_id": eid,
            "performance_id": pid,
            "interval_seconds": None if start is None else [start, end],
            "space_id": selected["space_id"],
            "dimension": len(vector),
            "array_artifact_id": self.artifact(folder / (eid + ".npz"), "array"),
        }
        save_json(folder / (eid + ".json"), result)
        return result

    def resolve(self, eid):
        safe_id(eid)
        path = artifacts() / "query_embeddings" / (eid + ".json")
        if not path.exists():
            raise ValueError("Unknown embedding ID")
        result = json.loads(path.read_text())
        info = self.artifact_info(result["array_artifact_id"])
        data = load_payload(info["path"], info["sha256"])
        return result, data

    def geometry(self, name, **a):
        if name == "encoder_info":
            return self.geo.encoder_info(a["space"])
        if name == "list_spaces":
            return {
                "spaces": self.geo.spaces(),
                "missing": "CNN spaces appear after training and indexing; no placeholder vectors",
            }
        if name == "search_dataset":
            k = a.get("k", 10)
            if not 1 <= k <= 30:
                raise ValueError("k must be1..30")
            query = self.registry.rows.get(getattr(self, "query_pid", None), {})
            rows = []
            for r in self.registry.state["rows"]:
                if (
                    r["role"] != "fit"
                    or not r["eligible_for_reference_index"]
                    or r["parent_group_id"] == query.get("parent_group_id")
                    or r["audio_sha256"] == query.get("audio_sha256")
                    or r["parent_group_id"] in query.get("duplicate_parent_groups", [])
                ):
                    continue
                if a.get("raag") and a["raag"] not in (r["label_id"], r["label_name"]):
                    continue
                if a.get("artist") and a["artist"] not in r["artist_ids"]:
                    continue
                rows.append(self.public_row(r["performance_id"]))
                if len(rows) >= k:
                    break
            return {"performances": rows}
        if name == "get_performance":
            return self.public_row(a["pid"])
        if name == "get_chunks":
            return {
                "chunks": [
                    {
                        k: c[k]
                        for k in (
                            "chunk_id",
                            "performance_id",
                            "start_seconds",
                            "end_seconds",
                            "valid_seconds",
                            "overlap_weight_seconds",
                        )
                    }
                    for c in self.registry.chunk_map[a["pid"]]
                ]
            }
        if name == "resolve_embedding":
            return self.resolve(a["eid"])[0]
        if name == "encode_passage":
            self.registry.interval(a["pid"], a["start"], a["end"])
            return self.embedding(a["pid"], a["space"], a["start"], a["end"])
        if name in ("get_embedding", "nearest_chunks"):
            cid = a["cid"]
            found = next(
                (
                    (pid, c)
                    for pid, cs in self.registry.chunk_map.items()
                    for c in cs
                    if c["chunk_id"] == cid
                ),
                None,
            )
            if not found:
                raise ValueError("Unknown chunk ID")
            pid, c = found
            if name == "get_embedding":
                return self.embedding(
                    pid, a["space"], c["start_seconds"], c["end_seconds"]
                )
            return self.geo.nearest(pid, a["space"], a.get("k", 10), cid)
        if name == "nearest_performances":
            return self.geo.nearest(a["pid"], a["space"], a.get("k", 10))
        if name == "compare_embeddings":
            left, x = self.resolve(a["eid_a"])
            right, y = self.resolve(a["eid_b"])
            if left["space_id"] != right["space_id"]:
                raise ValueError("Cannot compare different vector spaces")
            u, v = x["vector"], y["vector"]
            shared = x["valid_blocks"] & y["valid_blocks"]
            if len(shared) == 3:
                if not shared[:2].all():
                    return {
                        "status": "insufficient_evidence",
                        "reason": "Missing shared melodic blocks",
                    }
                mask = np.repeat(shared, [120, 3, 144])
                u, v = u[mask], v[mask]
            u = u / max(np.linalg.norm(u), 1e-12)
            v = v / max(np.linalg.norm(v), 1e-12)
            cosine = float(np.clip(u @ v, -1, 1))
            return {
                "space_id": left["space_id"],
                "cosine": cosine,
                "angle_degrees": float(np.degrees(np.arccos(cosine))),
                "euclidean": float(np.linalg.norm(u - v)),
            }
        if name == "nearest_melodic_phrases":
            self.registry.interval(a["pid"], a["start"], a["end"])
            shortlist = self.geo.nearest(
                a["pid"],
                "melodic",
                min(a.get("k", 10), 10),
                interval=[a["start"], a["end"]],
            )
            matches = []
            for ref in shortlist["neighbours"][:5]:
                result = self.compare_contours(
                    a["pid"],
                    [a["start"], a["end"]],
                    ref["performance_id"],
                    ref["interval_seconds"],
                )
                matches.append({"reference": ref, "alignment": result})
            return {
                "matches": matches,
                "shortlist_method": "compatible melodic descriptor cosine; then continuous-run DTW",
                "comparison_cap": 5,
            }
        if name == "reference_diversity":
            entries = []

            def collect(x):
                if isinstance(x, dict):
                    if "parent_group_id" in x:
                        row = self.registry.state["by_id"].get(x.get("performance_id"))
                        query = self.registry.rows.get(
                            getattr(self, "query_pid", None), {}
                        )
                        if (
                            row
                            and row["role"] == "fit"
                            and row["parent_group_id"] != query.get("parent_group_id")
                            and row["audio_sha256"] != query.get("audio_sha256")
                            and row["parent_group_id"]
                            not in query.get("duplicate_parent_groups", [])
                        ):
                            entries.append(row)
                    for v in x.values():
                        collect(v)
                elif isinstance(x, list):
                    for v in x:
                        collect(v)

            for eid in a["evidence_ids"]:
                if eid not in self.evidence:
                    raise ValueError("Unknown evidence ID")
                collect(self.evidence[eid])
            return {
                "distinct_parents": len({r["parent_group_id"] for r in entries}),
                "known_artist_ids": len(
                    {v for r in entries for v in r.get("artist_ids", []) if v}
                ),
                "unknown_artists_not_inferred": True,
            }
        if name == "classification_baseline":
            import torch

            from meikural.training import load_release

            choice = a["model_version"]
            if choice == "v2_pitch":
                import subprocess
                import sys

                source = self.registry.row(a["pid"])
                from meikural.common import file_hash

                if file_hash(source["source_path"]) != source["audio_sha256"]:
                    raise ValueError("Query source changed")

                result = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "AI_system_v4/scripts/v2_control.py"),
                        "--audio",
                        self.registry.row(a["pid"])["source_path"],
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=120,
                )
                if result.returncode:
                    return {
                        "status": "unavailable",
                        "reason": "Historical V2 compatibility/extraction check failed",
                        "diagnostic": result.stderr[-1200:],
                    }
                return json.loads(result.stdout)
            spaces = {s["choice"]: s for s in self.geo.spaces()}
            if choice in ("culturemert", "muq"):
                return {
                    "status": "unavailable",
                    "reason": "Frozen pretrained encoder has no supervised classifier; use nearest_performances or nearest_chunks",
                    "encoder": choice,
                }
            if choice not in spaces or choice == "melodic":
                raise FileNotFoundError("Selected trained CNN classifier unavailable")
            vector, _ = self.geo.encode(a["pid"], choice)
            model, run, _ = load_release(models_root() / choice, self.registry.state)
            with torch.inference_mode():
                scores = model.classifier(torch.from_numpy(vector)).numpy()
            ranking = np.argsort(-scores)[:5]
            names = {
                r["label_id"]: r["label_name"]
                for r in self.registry.state["rows"]
                if r["role"] == "fit"
            }
            return {
                "model_version": choice,
                "candidates": [
                    {
                        "label_id": run["labels"][i],
                        "label_name": names[run["labels"][i]],
                        "logit": float(scores[i]),
                    }
                    for i in ranking
                ],
                "interpretation": "uncalibrated classifier ranking, not supported identity probabilities",
            }
        if name in ("trajectory", "find_changes"):
            pid = a["pid"]
            chunks = self.registry.chunk_map[pid]
            indices = (
                range(len(chunks))
                if a.get("all_chunks", False)
                else np.unique(
                    np.linspace(
                        0,
                        max(0, len(chunks) - 1),
                        min(config()["tools"]["trajectory_max_chunks"], len(chunks)),
                        dtype=int,
                    )
                )
            )
            vectors = []
            intervals = []
            skipped = []
            for i in indices:
                c = chunks[i]
                try:
                    v, valid = self.geo.encode(
                        pid, a["space"], c["start_seconds"], c["end_seconds"]
                    )
                except (ValueError, FileNotFoundError) as error:
                    skipped.append({"chunk_id": c["chunk_id"], "reason": str(error)})
                    continue
                if valid.all():
                    vectors.append(v)
                    intervals.append([c["start_seconds"], c["end_seconds"]])
                else:
                    skipped.append(
                        {
                            "chunk_id": c["chunk_id"],
                            "reason": "Invalid embedding blocks",
                        }
                    )
            if not vectors:
                return {
                    "status": "insufficient_evidence",
                    "reason": "No compatible valid trajectory vectors",
                }
            matrix = np.asarray(vectors)
            delta = np.linalg.norm(np.diff(matrix, axis=0), axis=1)
            median = float(np.median(delta)) if len(delta) else 0
            threshold = (
                median
                + config()["tools"]["change_mad_multiplier"]
                * float(np.median(np.abs(delta - median)))
                if len(delta)
                else 0
            )
            selected, reference_data, _ = self.geo.memory(a["space"])
            reference_vectors = reference_data["chunk_vectors"]
            reference_ids = reference_data["chunk_ids"]
            reference_pids = reference_data["chunk_performance_ids"]
            query = self.registry.row(pid)
            excluded = set(query.get("duplicate_parent_groups", [])) | {
                query["parent_group_id"]
            }
            support = []
            checked = set()
            for interval, vector in zip(intervals, matrix):
                scores = reference_vectors @ vector
                nearest = []
                seen = set()
                for index in np.argsort(-scores):
                    refpid = str(reference_pids[index])
                    row = self.registry.row(refpid)
                    if (
                        row["parent_group_id"] in excluded
                        or row["parent_group_id"] in seen
                        or row["audio_sha256"] == query["audio_sha256"]
                    ):
                        continue
                    if (
                        selected["choice"] == "melodic"
                        and not reference_data["chunk_valid_blocks"][index].all()
                    ):
                        continue
                    if refpid not in checked:
                        from meikural.common import file_hash

                        if file_hash(row["source_path"]) != row["audio_sha256"]:
                            raise ValueError("Trajectory reference source changed")
                        checked.add(refpid)
                    seen.add(row["parent_group_id"])
                    nearest.append(
                        {
                            "chunk_id": str(reference_ids[index]),
                            "performance_id": refpid,
                            "parent_group_id": row["parent_group_id"],
                            "label_id": row["label_id"],
                            "label_name": row["label_name"],
                            "cosine": float(scores[index]),
                        }
                    )
                    if len(nearest) == 3:
                        break
                support.append(
                    {"interval_seconds": interval, "reference_candidates": nearest}
                )
            return {
                "vectors": matrix,
                "intervals": intervals,
                "distances": delta,
                "support": support,
                "candidate_changes": [
                    {"at_seconds": intervals[i + 1][0], "distance": float(v)}
                    for i, v in enumerate(delta)
                    if v > threshold
                ],
                "heuristic_threshold": threshold,
                "sampled_chunks": len(vectors),
                "total_chunks": len(chunks),
                "all_chunks_requested": a.get("all_chunks", False),
                "skipped_chunks": skipped,
                "warning": "Every prepared window attempted; candidate changes are not verified raag transitions"
                if a.get("all_chunks", False)
                else f"At most {config()['tools']['trajectory_max_chunks']} distributed windows; candidate changes are not verified raag transitions",
            }
        if name in (
            "raag_neighbourhood",
            "compare_regions",
            "embedding_health",
            "project_pca",
            "plot_dimensions",
        ):
            selected, data, _ = self.geo.memory(a["space"])
            vectors = data["performance_vectors"]
            ids = data["performance_ids"]
            if selected["choice"] == "melodic":
                complete = data["performance_valid_blocks"].all(1)
                vectors, ids = vectors[complete], ids[complete]
                if a.get("pid") and not self.geo.encode(a["pid"], a["space"])[1].all():
                    return {
                        "status": "insufficient_evidence",
                        "reason": "Regional/PCA statistics require all melodic blocks; masked nearest-neighbour comparison remains available",
                    }
            if len(vectors) < 2:
                return {
                    "status": "insufficient_evidence",
                    "reason": "At least two complete reference vectors are required",
                }
            if name == "embedding_health":
                return __import__(
                    "meikural.training", fromlist=["embedding_health"]
                ).embedding_health(vectors)
            if name in ("raag_neighbourhood", "compare_regions"):
                requested = (
                    [a["raag"]] if name == "raag_neighbourhood" else a["raags"][:10]
                )
                result = []
                query = (
                    None
                    if name == "raag_neighbourhood"
                    else self.geo.encode(a["pid"], a["space"])[0]
                )
                for raag in requested:
                    mask = np.array(
                        [self.registry.row(str(pid))["label_id"] == raag for pid in ids]
                    )
                    subset = vectors[mask]
                    result.append(
                        {
                            "raag_id": raag,
                            "reference_assets": len(subset),
                            "distinct_parents": len(
                                {
                                    self.registry.row(str(pid))["parent_group_id"]
                                    for pid in ids[mask]
                                }
                            ),
                            "mean": subset.mean(0) if len(subset) else None,
                            "coordinate_variance": subset.var(0)
                            if len(subset)
                            else None,
                            "query_cosines": subset @ query
                            if query is not None and len(subset)
                            else None,
                        }
                    )
                return {
                    "space_id": selected["space_id"],
                    "regions": result,
                    "warning": "Empirical regions may overlap; no calibrated radius/probability",
                }
            pid = a.get("pid")
            query = self.geo.encode(pid, a["space"])[0] if pid else None
            if name == "project_pca":
                if a.get("raags"):
                    include = np.asarray(
                        [
                            self.registry.row(str(pid))["label_id"] in a["raags"]
                            for pid in ids
                        ]
                    )
                    vectors = vectors[include]
                    if len(vectors) < 2:
                        return {
                            "status": "insufficient_evidence",
                            "reason": "PCA needs at least two selected fitting references",
                        }
                mean = vectors.mean(0)
                _, singular, axes = np.linalg.svd(vectors - mean, full_matrices=False)
                coordinates = (vectors - mean) @ axes[:2].T
                q = (query - mean) @ axes[:2].T
                trajectory = self.geometry("trajectory", pid=pid, space=a["space"])
                points = (
                    (trajectory["vectors"] - mean) @ axes[:2].T
                    if "vectors" in trajectory
                    else q[None]
                )
                image = self.plot(
                    [name, selected["space_id"], pid, a.get("raags")],
                    lambda ax: (
                        ax.scatter(coordinates[:, 0], coordinates[:, 1], s=8),
                        ax.scatter(q[0], q[1], s=90, marker="*"),
                        ax.plot(
                            points[:, 0],
                            points[:, 1],
                            color="#b98032",
                            label="Query trajectory",
                        ),
                        ax.set_xlabel("Reference PCA1"),
                        ax.set_ylabel("Reference PCA2"),
                    ),
                )
                return {
                    "artifact_id": image,
                    "fit_scope": "fitting reference vectors only",
                    "query_coordinate": q,
                    "trajectory_coordinates": points,
                    "trajectory_intervals": trajectory.get("intervals", []),
                    "explained_fraction": np.square(singular[:2])
                    / max(np.square(singular).sum(), 1e-12),
                    "warning": "Projection is not used for neighbour retrieval",
                }
            x, y = a["dim_x"], a["dim_y"]
            if max(x, y) >= vectors.shape[1]:
                raise ValueError("Coordinate outside selected space")
            image = self.plot(
                [name, selected["space_id"], x, y, pid],
                lambda ax: (
                    ax.scatter(vectors[:, x], vectors[:, y], s=8),
                    ax.scatter(query[x], query[y], marker="*", s=90)
                    if query is not None
                    else None,
                    ax.set_xlabel(str(x)),
                    ax.set_ylabel(str(y)),
                ),
            )
            return {
                "artifact_id": image,
                "space_id": selected["space_id"],
                "coordinates": [x, y],
            }
        raise ValueError("Unknown geometry tool")

    def master(self, name, **a):
        if name == "get_capabilities":
            with self.books.connect() as db:
                sources = db.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
                rules = db.execute(
                    "SELECT COUNT(*) FROM raag_rules WHERE review_status='reviewed'"
                ).fetchone()[0]
            return {
                "tools": [
                    name for name in self.catalogue if name != "stage_correction"
                ],
                "spaces": self.geo.spaces(),
                "source_count": sources,
                "reviewed_musical_rules": rules,
                "identity_policy": "tentative_or_abstain; no calibrated acceptance",
                "historical_classifier_control": "v2_pitch; original protocol is verified on invocation, no V4 vector space",
                "encoder_independent_tools": True,
            }
        if name == "inspect_artifact":
            return self.artifact_info(a["artifact_id"])
        if name == "get_evidence":
            if any(e not in self.evidence for e in a["evidence_ids"]):
                raise ValueError("Unknown evidence ID")
            return {"evidence": [self.evidence[e] for e in a["evidence_ids"]]}
        if name == "check_evidence":
            if any(e not in self.evidence for e in a["evidence_ids"]):
                raise ValueError("Unknown evidence ID")

            def verify_links(value):
                if isinstance(value, dict):
                    for key, item in value.items():
                        if key in ("artifact_id", "array_artifact_id") and isinstance(
                            item, str
                        ):
                            self.artifact_info(item)
                        if key == "source_id" and isinstance(item, str):
                            self.books.source(item)
                        verify_links(item)
                elif isinstance(value, list):
                    for item in value:
                        verify_links(item)

            for eid in a["evidence_ids"]:
                verify_links(self.evidence[eid])
            return {
                "valid": True,
                "checked_ids": a["evidence_ids"],
                "scope": "source/numeric provenance, not musical truth",
            }
        if name == "request_user_input":
            return {"status": "needs_user", "question": a["question"]}
        if name == "stage_correction":
            self.registry.interval(a["pid"], *a["interval"])
            record = dict(a, status="staged_unreviewed", learning_applied=False)
            identifier = digest(record)
            save_json(artifacts() / "feedback" / (identifier + ".json"), record)
            return record
        if self.ledger is None:
            raise ValueError("Investigation state unavailable outside a run")
        if name == "get_investigation_state":
            return self.ledger
        if name == "add_hypothesis":
            identifier = "H" + str(len(self.ledger["hypotheses"]) + 1)
            record = dict(a, id=identifier, status="proposed")
            self.ledger["hypotheses"].append(record)
            return record
        if name == "update_hypothesis":
            if any(e not in self.evidence for e in a["evidence_ids"]):
                raise ValueError("Unknown evidence ID")
            record = next(
                (r for r in self.ledger["hypotheses"] if r["id"] == a["id"]), None
            )
            if record is None:
                raise ValueError("Unknown hypothesis")
            record.update(status=a["status"], evidence_ids=a["evidence_ids"])
            return record
        if name == "compare_hypotheses":
            return {
                "hypotheses": [
                    h for h in self.ledger["hypotheses"] if h["id"] in a["ids"]
                ]
            }
        if name in ("dispatch", "finalise"):
            raise ValueError("Use structured dispatch/finalise action, not a tool call")
        raise ValueError("Unknown master tool")
