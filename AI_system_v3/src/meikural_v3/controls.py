"""Train-parent-only frozen-MERT mean prototype control on identical development roles."""

import numpy as np

from meikural_v3.common import digest, freeze_json, output
from meikural_v3.data import prepared
from meikural_v3.external import classification_report
from meikural_v3.features import Features
from meikural_v3.training import role_groups


def mean_embedding(windows):
    positions = np.concatenate(
        [
            np.floor(w["position"][0][w["valid"][0]].numpy() * 25 + 0.0001).astype(int)
            for w in windows
        ]
    )
    _, inverse, counts = np.unique(positions, return_inverse=True, return_counts=True)
    values = np.concatenate([w["acoustic"][0][w["valid"][0]].numpy() for w in windows])
    mean = (values / counts[inverse, None]).sum(0) / len(counts)
    return mean / max(np.linalg.norm(mean), 1e-12)


def evaluate_controls(cfg):
    registry, _ = prepared(cfg)
    extractor = Features(cfg, registry)
    descriptors = {}
    for role in ("fit", "selection"):
        for group, rows in role_groups(registry, role).items():
            vectors = [
                mean_embedding(
                    extractor.load(extractor.receipt_path(row["file_checksum"]))[0]
                )
                for row in rows
            ]
            z = np.mean(vectors, axis=0)
            descriptors[group] = {
                "truth": rows[0]["label_id"],
                "role": role,
                "embedding": z / max(np.linalg.norm(z), 1e-12),
            }
    labels = registry.labels
    centroids = []
    for label in labels:
        z = np.mean(
            [
                r["embedding"]
                for r in descriptors.values()
                if r["role"] == "fit" and r["truth"] == label
            ],
            axis=0,
        )
        centroids.append(z / max(np.linalg.norm(z), 1e-12))
    predictions = [
        {
            "group": group,
            "truth": row["truth"],
            "logits": (np.asarray(centroids) @ row["embedding"]).tolist(),
        }
        for group, row in descriptors.items()
        if row["role"] == "selection"
    ]
    report = classification_report(predictions, labels)
    report.update(
        kind="frozen_MERT_overlap_corrected_mean_class_prototype",
        registry=registry.identity,
        feature_protocol=extractor.protocol,
        fit_groups=sorted(
            group for group, row in descriptors.items() if row["role"] == "fit"
        ),
        rows=predictions,
        scope="Identical exploratory development roles; comparative cosine scores, not calibrated probabilities",
    )
    return freeze_json(
        output(cfg)
        / "controls"
        / (digest([registry.identity, extractor.protocol]) + ".json"),
        report,
    )
