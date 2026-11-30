"""Deterministic coverage evidence collected before the language model reasons."""


def coverage_intervals(intervals, duration):
    """Measure the union, never double-count overlapping windows."""
    end = 0.0
    covered = 0.0
    gaps = []
    for start, stop in sorted(intervals):
        start, stop = max(0.0, start), min(duration, stop)
        if stop <= start:
            continue
        if start > end + 1e-6:
            gaps.append([end, start])
        covered += max(0.0, stop - max(start, end))
        end = max(end, stop)
    if end < duration - 1e-6:
        gaps.append([end, duration])
    return {"covered_seconds": covered, "gaps": gaps}


def collect_coverage(registry, pid, space, record):
    """record uses the same role/schema guards and ledger as model tool calls."""
    duration = float(registry.row(pid)["duration_seconds"])
    references = record(
        "geometry", "nearest_performances", {"pid": pid, "space": space, "k": 3}
    )
    scan = record(
        "geometry", "trajectory", {"pid": pid, "space": space, "all_chunks": True}
    )
    measured = scan["result"].get("measurements", {})
    intervals = measured.get("intervals", [])
    union = coverage_intervals(intervals, duration)
    width = min(30.0, duration)
    starts = sorted({0.0, round((duration - width) / 2, 6), round(duration - width, 6)})
    passages = []
    acoustic_intervals = []
    for start in starts:
        stop = min(duration, start + width)
        entries = [
            record(
                "acoustic",
                tool,
                {
                    "pid": pid,
                    "start": start,
                    "end": stop,
                    **({"relative": False} if tool == "spectrogram" else {}),
                },
            )
            for tool in ("waveform", "pitch_contour", "spectrogram")
        ]
        successful = [e for e in entries if e["result"].get("status") == "ok"]
        if len(successful) == len(entries):
            acoustic_intervals.append([start, stop])
        pitch = entries[1]["result"].get("measurements", {})
        passages.append(
            {
                "interval_seconds": [start, stop],
                "evidence_ids": [e["evidence_id"] for e in entries],
                "successful_tools": [e["tool"] for e in successful],
                "voiced_proxy_fraction": pitch.get("voiced_proxy_fraction"),
                "pitch_median_hz": pitch.get("pitch_median_hz"),
            }
        )
    total = len(registry.chunk_map[pid])
    successful = measured.get("sampled_chunks", 0)
    scan_complete = (
        scan["result"].get("status") == "ok"
        and total > 0
        and successful == total
        and not union["gaps"]
    )
    return {
        "status": "complete"
        if scan_complete
        and references["result"].get("status") == "ok"
        and all(len(p["successful_tools"]) == 3 for p in passages)
        else "partial",
        "duration_seconds": duration,
        "total_windows": total,
        "scanned_windows": successful,
        "embedding_scan": union,
        "scan_evidence_id": scan["evidence_id"],
        "reference_evidence_id": references["evidence_id"],
        "whole_recording_neighbours": references["result"]
        .get("measurements", {})
        .get("neighbours", []),
        "candidate_changes": measured.get("candidate_changes", []),
        "passage_neighbours": [
            measured["support"][i]
            for i in sorted(
                {
                    0,
                    len(measured.get("support", [])) // 2,
                    len(measured.get("support", [])) - 1,
                }
            )
            if i >= 0 and i < len(measured.get("support", []))
        ],
        "acoustic_passages": passages,
        "detailed_acoustics": coverage_intervals(acoustic_intervals, duration),
        "meaning": "Every prepared window is attempted in chronological order. Detailed acoustics sample start/middle/end only; embedding coverage is not exhaustive acoustic or musical understanding. Read gaps and failed tools explicitly.",
    }


def collect_initial_knowledge(evidence, pid, space, record):
    """Seed cited knowledge before model delegation can stall on another role."""
    refs = next(
        (
            e
            for e in evidence.values()
            if e["tool"] == "nearest_performances"
            and e["arguments"].get("pid") == pid
            and e["arguments"].get("space") == space
        ),
        None,
    )
    if refs is None:
        refs = record(
            "geometry", "nearest_performances", {"pid": pid, "space": space, "k": 3}
        )
    neighbours = list(refs["result"].get("measurements", {}).get("neighbours", []))
    # Passage candidates add alternatives when whole-recording hits share one label.
    for entry in evidence.values():
        if (
            entry["tool"] == "trajectory"
            and entry["arguments"].get("pid") == pid
            and entry["arguments"].get("space") == space
        ):
            for passage in entry["result"].get("measurements", {}).get("support", []):
                neighbours.extend(passage.get("reference_candidates", []))
    candidates = []
    for row in neighbours:
        name = row.get("label_name")
        if name and name not in candidates:
            candidates.append(name)
    ids = []
    candidate_ids = [
        next(
            (
                r.get("label_id") or name
                for r in neighbours
                if r.get("label_name") == name
            ),
            name,
        )
        for name in candidates[:3]
    ]
    for name, raag_id in zip(candidates[:3], candidate_ids):
        for tool in (
            "get_raag_rules",
            "get_pakad",
            "get_aroha_avaroha",
            "get_chalan",
            "get_related_raags",
            "knowledge_coverage",
        ):
            ids.append(record("knowledge", tool, {"raag": raag_id})["evidence_id"])
        ids.append(
            record("knowledge", "query_relationships", {"concept": raag_id})[
                "evidence_id"
            ]
        )
        ids.append(
            record("knowledge", "search_corpus", {"query": name, "k": 3})["evidence_id"]
        )
    if candidates:
        ids.append(
            record("knowledge", "compare_raag_rules", {"raags": candidate_ids})[
                "evidence_id"
            ]
        )
    return {
        "candidates": candidates[:3],
        "evidence_ids": ids,
        "status": "collected" if candidates else "unavailable",
        "conditional_tools": {
            "find_raags_by_swaras": "Requires actually measured swaras; specialist may call after acoustic evidence.",
            "get_taal_rules": "Requires a justified named taal hypothesis; tempo alone does not supply one.",
        },
        "meaning": "Lookups may be unavailable; cited text remains unreviewed. No rules or musical hypotheses are fabricated.",
    }
