"""Cross-fitted novelty scores and reversible opt-in discovery; neither names a new raag."""

import json
import time

import numpy as np
from scipy.optimize import minimize

from meikural_v3.common import (
    digest,
    file_hash,
    output,
    save_json,
    save_npz,
    verified_npz,
)
from meikural_v3.data import prepared
from meikural_v3.evaluation import ensemble_scores
from meikural_v3.features import Features
from meikural_v3.training import fit, load, role_groups


def novelty_features(row, references):
    z = np.asarray(row["embedding"], float)
    neighbours = np.asarray([r["embedding"] for r in references]) @ z
    centroids = []
    for label in sorted({r["truth"] for r in references}):
        centre = np.mean(
            [r["embedding"] for r in references if r["truth"] == label], axis=0
        )
        centroids.append(centre / max(np.linalg.norm(centre), 1e-12))
    order = np.argsort(-neighbours, kind="stable")[:10]
    labels = [references[i]["truth"] for i in order]
    margin = np.sort(np.asarray(row["logits"], float))
    return np.asarray(
        [
            1 - float((np.asarray(centroids) @ z).max()),
            -float(margin[-1] - margin[-2]) if len(margin) > 1 else 0,
            row.get("disagreement", 0),
            1 - max(labels.count(k) for k in set(labels)) / len(labels),
        ]
    )


def fit_logistic(X, y):
    X, y = np.asarray(X, float), np.asarray(y, float)
    if (
        X.ndim != 2
        or X.shape[1] != 4
        or len(X) != len(y)
        or set(y) != {0, 1}
        or not np.isfinite(X).all()
    ):
        raise ValueError("Finite known/novel cross-fit examples required")
    mean, scale = X.mean(0), X.std(0).clip(1e-4)
    z = (X - mean) / scale

    def objective(w):
        logits = z @ w[:-1] + w[-1]
        return float(
            (np.logaddexp(0, logits) - y * logits).mean()
            + 0.5 * (w[:-1] ** 2).sum() / len(z)
        )

    result = minimize(objective, np.zeros(5), method="BFGS")
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Novelty optimisation failed")
    return {
        "mean": mean,
        "scale": scale,
        "weight": result.x[:-1],
        "bias": np.asarray(result.x[-1]),
    }


def train_novelty(cfg):
    registry, _ = prepared(cfg)
    _, target_release = load(cfg)
    extractor = Features(cfg, registry)
    groups = role_groups(registry, "fit")
    labels = sorted({v[0]["label_id"] for v in groups.values()})
    base = output(cfg) / "novelty"
    base.mkdir(exist_ok=True)
    if (base / "detector.json").exists():
        meta = json.loads((base / "detector.json").read_text())
        if (
            meta["target_release"] != target_release["identity"]
            or meta["feature_protocol"] != extractor.protocol
        ):
            raise ValueError("Existing novelty run differs; choose a new version")
        verified_npz(base / "detector.npz", meta["payload_sha256"])
        return meta
    X, y, receipts = [], [], []
    for fold in range(3):
        withheld = set(labels[fold::3])
        support, queries, selection_rows = [], [], []
        for label in labels:
            members = sorted(
                (g, rows) for g, rows in groups.items() if rows[0]["label_id"] == label
            )
            if label in withheld:
                queries.extend(rows for _, rows in members)
            elif len(members) >= 3:
                queries.append(members[-1][1])
                selection_rows.extend(
                    dict(row, role="selection") for row in members[-2][1]
                )
                support.extend(row for _, rows in members[:-2] for row in rows)
            else:
                support.extend(row for _, rows in members for row in rows)
        known_queries = [
            rows for rows in queries if rows[0]["label_id"] not in withheld
        ]
        if not known_queries:
            raise ValueError("Insufficient fit-only cross-fit support")
        # A separately versioned episode overlay promotes no protected source into fitting.
        selected = support + selection_rows
        episode_cfg = dict(
            cfg,
            version=f"{cfg['version']}_novelty_fold_{fold}",
            smoke=True,
            fit_only_episode=True,
        )
        episode_cfg.pop("warm_start_release", None)
        episode_cfg["training"] = dict(
            cfg["training"],
            max_epochs=cfg["training"].get(
                "novelty_epochs", cfg["training"]["max_epochs"]
            ),
            early_stop_patience=5,
        )
        episode_cfg["perception"] = dict(
            cfg["perception"], ensemble_seeds=[cfg["seed"]]
        )
        folder = base / f"fold_{fold}"
        fit(episode_cfg, selected=selected, target=folder, resume=True)
        models, release = load(episode_cfg, folder, cfg.get("evaluation_device", "cpu"))
        support_groups = role_groups(registry, "fit", support)
        references = ensemble_scores(
            models, extractor, support_groups, cfg.get("evaluation_device", "cpu")
        )
        for rows in queries:
            group = rows[0]["evidence_group"]
            assert group not in release["fit_groups"]
            result = ensemble_scores(
                models, extractor, {group: rows}, cfg.get("evaluation_device", "cpu")
            )[0]
            is_novel = result["truth"] in withheld
            if is_novel and result["truth"] in release["labels"]:
                raise ValueError("Novel query identity entered episode fitting")
            X.append(novelty_features(result, references))
            y.append(int(is_novel))
            receipts.append(
                {
                    "fold": fold,
                    "group": group,
                    "novel": is_novel,
                    "episode_release": release["identity"],
                }
            )
    destination = base / "detector.npz"
    save_npz(destination, **fit_logistic(X, y))
    meta = {
        "registry": registry.identity,
        "target_release": target_release["identity"],
        "feature_protocol": extractor.protocol,
        "receipts": receipts,
        "payload_sha256": file_hash(destination),
        "status": "fit_only_crossfit_novelty_ranking_not_calibrated_unknown_probability",
        "cutoff": None,
    }
    save_json(base / "detector.json", meta)
    return meta


def mutual_groups(vectors, cutoff, k=10):
    vectors = np.asarray(vectors, float)
    if (
        vectors.ndim != 2
        or not len(vectors)
        or not np.isfinite(vectors).all()
        or not -1 <= cutoff <= 1
    ):
        raise ValueError("Invalid discovery inputs")
    norms = np.linalg.norm(vectors, axis=1)
    if (norms <= 0).any():
        raise ValueError("Zero discovery embedding")
    z = vectors / norms[:, None]
    similarities = z @ z.T
    np.fill_diagonal(similarities, -np.inf)
    neighbours = [
        set(np.argsort(-row, kind="stable")[: min(k, len(z) - 1)])
        for row in similarities
    ]
    parent = list(range(len(z)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i in range(len(z)):
        for j in neighbours[i]:
            if i in neighbours[j] and similarities[i, j] >= cutoff:
                parent[root(i)] = root(j)
    result = {}
    for i in range(len(z)):
        result.setdefault(root(i), []).append(i)
    return list(result.values())


def discover(cfg, ledger, cutoff=None):
    folder = output(cfg) / "discovery"
    observations = sorted(folder.glob("observations/*.json"))
    rows = [json.loads(p.read_text()) for p in observations]
    for row in rows:
        if (
            file_hash(row["path"]) != row["checksum"]
            or ledger.engine.origin(row["path"])["protected"]
        ):
            raise ValueError("Discovery source changed or became protected")
    if any(r["protected"] for r in rows) or len({r["parent"] for r in rows}) != len(
        rows
    ):
        raise ValueError("Protected or duplicate parent in discovery")
    if not rows or cutoff is None:
        return {
            "status": "review_queue_only",
            "observations": len(rows),
            "reason": "Explicit experimental cutoff required; no fitted discovery policy",
        }
    if len({r["release_id"] for r in rows}) != 1:
        raise ValueError("Embedding versions cannot share a discovery graph")
    groups = mutual_groups([r["embedding"] for r in rows], cutoff)
    report = {
        "status": "experimental_provisional_groups_not_new_raag_claims",
        "cutoff": cutoff,
        "groups": [
            {
                "id": digest(sorted(rows[i]["parent"] for i in group))[:24],
                "members": [rows[i]["analysis_id"] for i in group],
                "parents": len(group),
                "reviewed_artists": None,
                "concept_promotion_allowed": False,
            }
            for group in groups
        ],
    }
    save_json(folder / ("snapshot_" + str(time.time_ns()) + ".json"), report)
    return report
