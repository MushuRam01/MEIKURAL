"""Exact evidence retrieval. Scores are not calibrated raag probabilities."""

import argparse
import importlib.metadata
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from ragsense.audio.stream import count_samples, decoder_version, windows
from ragsense.common import ROOT, file_hash, read_rows, save_json
from ragsense.features.catalog import unit_summary
from ragsense.retrieval.index import ExactIndex


def summarise_neighbors(references, label_names, k):
    references = references[:k]
    votes = Counter(r["label_id"] for r in references)
    ranking = [
        {
            "concept_id": label,
            "name": label_names[label],
            "support": count / len(references),
            "mean_reference_cosine": float(
                np.mean([r["cosine"] for r in references if r["label_id"] == label])
            ),
        }
        for label, count in votes.items()
    ]
    ranking.sort(
        key=lambda r: (-r["support"], -r["mean_reference_cosine"], r["concept_id"])
    )
    return {
        "status": "retrieval_only" if references else "no_references",
        "references": references,
        "ranking": ranking,
        "requested_k": k,
        "actual_k": len(references),
        "score_meaning": "comparative cosine and group vote support; not probabilities",
    }


def search(index, vector, query, k=3, _scores=None):
    if not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")
    z = unit_summary(
        vector, index.manifest["dimension"], index.manifest["norm_tolerance"]
    )
    if index.manifest["experiment"] == "primary" and query.get("split") in {
        "validation",
        "test",
    }:
        artists = set(query.get("all_artist_ids", []))
        if not artists:
            raise ValueError("Primary evaluation requires known artist credits")
        if any(
            artists & set(r.get("all_artist_ids", []))
            or query.get("split_group") == r["split_group"]
            for r in index.references
        ):
            raise ValueError("Primary artist/split leakage detected")
    scores = np.clip(index.vectors @ z if _scores is None else _scores, -1, 1)
    tie = np.array(
        [
            f"{r['inventory_id']}:{r['chronological_index']:012d}"
            for r in index.references
        ]
    )
    order = np.lexsort((tie, -scores))
    references = []
    groups = set()
    for j in order:
        r = index.references[int(j)]
        if any(
            query.get(key) is not None and query[key] == r[key]
            for key in ["file_checksum", "parent_recording_id", "evidence_group"]
        ):
            continue
        group = r["evidence_group"]
        if group in groups:
            continue
        groups.add(group)
        references.append(dict(r, cosine=float(scores[j])))
        if len(references) == k:
            break
    return summarise_neighbors(references, index.labels, k)


def search_many(index, vectors, queries, k, batch_size=32):
    if batch_size <= 0 or len(vectors) != len(queries):
        raise ValueError("Invalid query batch")
    results = []
    for start in range(0, len(vectors), batch_size):
        block = np.stack(
            [
                unit_summary(
                    z, index.manifest["dimension"], index.manifest["norm_tolerance"]
                )
                for z in vectors[start : start + batch_size]
            ]
        )
        scores = block @ index.vectors.T
        results.extend(
            search(index, z, q, k, _scores=s)
            for z, q, s in zip(
                block, queries[start : start + batch_size], scores, strict=True
            )
        )
    return results


def aggregate(results, label_names):
    usable = [r for r in results if r.get("ranking") and r["valid_duration_s"] > 0]
    total = sum(r["valid_duration_s"] for r in usable)
    scores = Counter()
    for row in usable:
        for candidate in row["ranking"]:
            scores[candidate["concept_id"]] += (
                row["valid_duration_s"] * candidate["support"]
            )
    ranking = [
        {
            "concept_id": c,
            "name": label_names.get(c, c),
            "support": float(value / total),
        }
        for c, value in scores.items()
    ]
    ranking.sort(key=lambda r: (-r["support"], r["concept_id"]))
    return {
        "status": "retrieval_only" if ranking else "no_prediction",
        "ranking": ranking,
        "usable_windows": len(usable),
        "failed_windows": len(results) - len(usable),
        "successful_window_duration_sum_s": total,
        "warning": "Duration-weighted descriptive scores; overlapping windows/excerpts are correlated",
    }


def query_audio(path, index, k=None, encoder=None):
    path = Path(path)
    cfg = index.manifest["encoder_config"]
    sr = cfg["sample_rate"]
    pipeline = index.manifest["pipeline_settings"]
    if (
        index.manifest.get("decoder") is not None
        and decoder_version() != index.manifest["decoder"]
    ):
        raise ValueError("Raw-query decoder differs from index feature protocol")
    if encoder is not None and hasattr(encoder, "cfg") and encoder.cfg != cfg:
        raise ValueError("Provided encoder configuration differs from index")
    window = round(pipeline["window_seconds"] * sr)
    stride = round(pipeline["stride_seconds"] * sr)
    for name, expected in index.manifest["extraction_code"].items():
        if file_hash(ROOT / name) != expected:
            raise ValueError("Raw-query extraction code differs from index protocol")
    total = count_samples(path, sr)
    if total < cfg["minimum_samples"]:
        return {
            "status": "insufficient_audio",
            "ranking": [],
            "windows": [],
            "duration_s": total / sr,
            "reason": "Below encoder minimum",
        }
    checksum = file_hash(path)
    identity = {"file_checksum": checksum}
    records_path = ROOT / pipeline["output_root"] / "recordings.jsonl"
    matches = (
        [r for r in read_rows(records_path) if r["file_checksum"] == checksum]
        if records_path.exists()
        else []
    )
    if matches:
        identity.update(
            parent_recording_id=matches[0]["parent_recording_id"],
            evidence_group=matches[0]["leakage_group"],
        )
    if encoder is None:
        from ragsense.encoders.mert import FrozenMERT

        with tempfile.TemporaryDirectory() as temporary:
            config_path = Path(temporary) / "encoder.json"
            save_json(config_path, cfg)
            encoder = FrozenMERT(config_path)
    rows = []
    for start, audio in windows(path, sr, total, window, stride):
        times = {
            "start_s": start / sr,
            "end_s": (start + len(audio)) / sr,
            "valid_duration_s": len(audio) / sr,
        }
        try:
            features = encoder.encode(audio, sr)
        except ValueError as error:
            if not str(error).startswith("insufficient_audio:"):
                raise
            rows.append(
                dict(
                    times,
                    status="insufficient_audio",
                    reason=str(error),
                    ranking=[],
                    references=[],
                )
            )
            continue
        rows.append(
            dict(
                times,
                **search(
                    index,
                    features["summary"],
                    identity,
                    k or index.manifest["settings"]["default_k"],
                ),
            )
        )
    result = aggregate(rows, index.labels)
    if rows and all(r["status"] == "insufficient_audio" for r in rows):
        result["status"] = "insufficient_audio"
    result.update(
        windows=rows,
        duration_s=total / sr,
        query_checksum=checksum,
        query_identity="registered_checksum"
        if matches
        else "unregistered_duplicate_status_unverified",
        index_identity=index.manifest["build_identity"],
        feature_protocol=index.manifest["feature_protocol"],
        index_scope=index.manifest["scope"],
        device=encoder.device,
        ground_truth_or_annotation_tonic_used=False,
        query_code_sha256=file_hash(__file__),
        query_versions={
            p: importlib.metadata.version(p)
            for p in ["torch", "torchaudio", "transformers", "numpy", "scipy"]
        },
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--k", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.k is not None and args.k <= 0:
        raise ValueError("k must be positive")
    result = query_audio(args.audio, ExactIndex.load(args.index), args.k)
    if args.output:
        save_json(args.output, result)
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
