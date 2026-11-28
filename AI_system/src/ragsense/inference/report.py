"""Static presentation/export of the same typed results returned by the live app."""

from pathlib import Path

import numpy as np


def plot(result, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (timeline, bars) = plt.subplots(
        1,
        2,
        figsize=(16, 6),
        gridspec_kw={"width_ratios": [2, 1]},
        layout="constrained",
    )
    names = result["class_labels"]
    labels = list(names)
    # The saved class-label map is name keyed by ID; model order is saved explicitly.
    labels = result.get("ordered_class_labels", labels)
    candidates = [r["concept_id"] for r in result["ranking"][:5]]
    if result.get("truth") and result["truth"] not in candidates:
        candidates.append(result["truth"])
    usable = [w for w in result["windows"] if w.get("scores") is not None]
    for label in candidates:
        if label not in labels:
            continue
        timeline.plot(
            [(w["start_s"] + w["end_s"]) / 120 for w in usable],
            [w["scores"][labels.index(label)] for w in usable],
            label=names[label],
        )
    timeline.set(
        xlabel="Input time (minutes)",
        ylabel="Comparative model score",
        title="Leading candidates; overlapping contexts are correlated",
    )
    if candidates:
        timeline.legend(fontsize=8)
    timeline.grid(alpha=0.2)
    ranked = result["ranking"][:10]
    bars.barh([r["name"] for r in ranked][::-1], [r["score"] for r in ranked][::-1])
    bars.set(xlabel="Real-duration-weighted model score", title="Overall ranking")
    truth = (
        (" | User label: " + result["truth_name"]) if result.get("truth_name") else ""
    )
    lead = result["ranking"][0]["name"] if ranked else "No prediction"
    fig.suptitle(
        Path(result["audio_path"]).name
        + "\nCandidate: "
        + lead
        + truth
        + " | Decision: "
        + result["decision"]["state"],
        fontsize=12,
    )
    fig.supxlabel(
        f"{result['model_version']} | {result['usable_windows']} usable windows | unresolved timeline {result['unresolved_duration_s']:.1f}s | scores are not verified musical identity",
        fontsize=9,
    )
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_melody(result, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not result.get("melody"):
        raise ValueError("No musical analysis requested")
    with np.load(result["melody"]["contour_path"], allow_pickle=False) as data:
        times = data["time_s"]
        pitch = data["pitch_hz"].copy()
        cents = data["cents"].copy()
    pitch[pitch <= 0] = np.nan
    for boundary in result["melody"]["block_boundaries_s"]:
        if len(times):
            i = min(int(np.searchsorted(times, boundary)), len(times) - 1)
            pitch[i] = np.nan
            cents[i] = np.nan
    stride = max(1, int(np.ceil(len(times) / 20000)))
    fig, (absolute, relative) = plt.subplots(
        2, 1, figsize=(13, 6), layout="constrained", sharex=True
    )
    absolute.plot(times[::stride] / 60, pitch[::stride], linewidth=0.6)
    absolute.set(
        ylabel="Estimated lead pitch (Hz)",
        title="Original-mix melody estimate; independently unvalidated",
    )
    tonic = result["melody"]["tuning"]["selected_hz"]
    if tonic:
        absolute.axhline(
            tonic, color="orange", linestyle="--", label=f"Estimated Sa {tonic:.2f} Hz"
        )
        absolute.legend()
    relative.plot(times[::stride] / 60, cents[::stride], linewidth=0.6)
    relative.set(xlabel="Input time (minutes)", ylabel="Cents relative to estimated Sa")
    fig.supxlabel(
        "Display subsampled for long files. Original fine-resolution contours/masks retained; no named note/ornament claims.",
        fontsize=9,
    )
    fig.savefig(path, dpi=120)
    plt.close(fig)
