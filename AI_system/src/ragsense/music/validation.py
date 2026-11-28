"""Independent human-reference interface; derived Saraga tracks cannot fill this contract."""

import json
from pathlib import Path

import numpy as np
from ragsense.audio.segments import segment
from ragsense.audio.stream import count_samples
from ragsense.common import ROOT, file_hash, save_json
from ragsense.features.catalog import Catalog, load_settings
from ragsense.music.melody import extract_pitch, recording_tuning


def pitch_errors(reference_hz, estimated_hz):
    truth = np.asarray(reference_hz, float)
    estimate = np.asarray(estimated_hz, float)
    if (
        truth.shape != estimate.shape
        or not np.isfinite(truth).all()
        or not np.isfinite(estimate).all()
        or np.any(truth < 0)
        or np.any(estimate < 0)
    ):
        raise ValueError("Invalid independent pitch reference")
    voiced = truth > 0
    predicted = estimate > 0
    both = voiced & predicted
    errors = 1200 * np.log2(estimate[both] / truth[both])
    absolute = np.abs(errors)
    modulo = np.abs((errors + 600) % 1200 - 600)
    return {
        "reference_voiced_frames": int(voiced.sum()),
        "raw_pitch_accuracy_50_cents": float(np.sum(absolute <= 50) / voiced.sum())
        if voiced.any()
        else None,
        "chroma_accuracy_50_cents": float(np.sum(modulo <= 50) / voiced.sum())
        if voiced.any()
        else None,
        "median_absolute_cents": float(np.median(absolute)) if len(absolute) else None,
        "voicing_precision": float(both.sum() / predicted.sum())
        if predicted.any()
        else None,
        "voicing_recall": float(both.sum() / voiced.sum()) if voiced.any() else None,
        "octave_error_frames": int(np.sum((modulo <= 50) & (absolute > 50))),
    }


def validate(cfg, manifest):
    reference = json.loads(Path(manifest).read_text())
    if reference.get("schema") != "independent-pitch-reference-1" or not reference.get(
        "rows"
    ):
        raise ValueError(
            "Provide an independently reviewed development reference, not supplied automatic tracks"
        )
    catalog = Catalog(load_settings(ROOT / cfg["retrieval_config"]))
    training = {
        r["file_checksum"]: r
        for r in catalog.records.values()
        if r["combined_fit_eligible"] and catalog.allowed(r)
    }
    results = []
    for row in reference["rows"]:
        if row.get("provenance") != "independent_human_review" or not row.get(
            "reviewer"
        ):
            raise ValueError("Human review provenance and reviewer required")
        path = Path(row["audio_path"])
        checksum = file_hash(path)
        if checksum != row["audio_sha256"] or checksum not in training:
            raise ValueError(
                "Reference must use approved development/training-pool audio, not protected evaluation"
            )
        start = float(row["start_s"])
        end = float(row["end_s"])
        audio = segment(path, start, end, cfg["melody"]["sample_rate"])
        times, pitch, confidence = extract_pitch(audio, cfg["melody"])
        points = np.asarray(row["pitch_points"], float)
        if (
            not np.isfinite(points).all()
            or points.ndim != 2
            or points.shape[1] != 2
            or len(points) < 10
            or np.any(points[:, 0] < start)
            or np.any(points[:, 0] >= end)
        ):
            raise ValueError(
                "Supply at least ten time/Hz points within the reviewed interval; zero means unvoiced"
            )
        if not len(times):
            estimated = np.zeros(len(points))
        else:
            index = np.minimum(
                np.searchsorted(times + start, points[:, 0]), len(times) - 1
            )
            estimated = pitch[index].copy()
            estimated[confidence[index] < cfg["melody"]["voicing_threshold"]] = 0
        total = count_samples(path, cfg["melody"]["sample_rate"])
        tonic = recording_tuning(path, total, cfg["melody"])
        truth = float(row["tonic_hz"])
        if not np.isfinite(truth) or truth <= 0:
            raise ValueError("Invalid reviewed tonic")
        error = (
            1200 * np.log2(tonic["selected_hz"] / truth)
            if tonic["selected_hz"]
            else None
        )
        results.append(
            {
                "audio_sha256": checksum,
                "reviewer": row["reviewer"],
                "pitch": pitch_errors(points[:, 1], estimated),
                "tonic_error_cents": float(error) if error is not None else None,
                "tonic_octave_corrected_error_cents": float(
                    abs((error + 600) % 1200 - 600)
                )
                if error is not None
                else None,
            }
        )
    report = {
        "reference_sha256": file_hash(manifest),
        "recordings": len({r["audio_sha256"] for r in results}),
        "results": results,
        "status": "independent_development_diagnostic",
        "automatic_promotion": False,
        "warning": "Limited reviewed coverage is not independent corpus-wide or film-song performance",
    }
    save_json(ROOT / cfg["output_root"] / "melody_validation.json", report)
    return report
