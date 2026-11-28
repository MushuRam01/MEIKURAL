import io

import numpy as np


def figure(result):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(12, 7),
        layout="constrained",
        gridspec_kw={"height_ratios": [2, 1]},
    )
    fig.patch.set_facecolor("#f6f4ed")
    top = result["ranking"][:5]
    if result["windows"]:
        # Score rows follow the saved ordered labels, never alphabetical display order.
        # Result carries its own class order to remain valid across later releases.
        labels = result["labels"]
        t = [(w["start_s"] + w["end_s"]) / 120 for w in result["windows"]]
        scores = np.asarray([w["scores"] for w in result["windows"]])
        for r in top:
            axes[0].plot(
                t,
                scores[:, labels.index(r["label_id"])],
                label=r["raag"],
                linewidth=1.5,
                marker="o" if len(t) == 1 else None,
                markersize=5,
            )
        axes[0].legend(loc="upper right", ncol=2, frameon=False)
        axes[0].set(xlabel="Time (minutes)", ylabel="Comparative score", ylim=(0, 1))
    axes[0].set_xlim(0, max(result["duration_s"] / 60, 1 / 60))
    lead = top[0]["raag"] if top else "No usable candidate"
    axes[0].set_title(f"Score timeline · leading candidate: {lead}", fontsize=11)
    hist = result.get("pitch_occupancy", [])
    if hist:
        axes[1].bar(np.arange(60) * 20 + 10, hist, width=18, color="#2a6256")
    axes[1].set(
        xlabel="Estimated cents above Sa, folded into one octave",
        ylabel="Pitch occupancy",
        xlim=(0, 1200),
    )
    axes[1].set_xticks(np.arange(0, 1201, 100))
    axes[1].grid(axis="y", alpha=0.15)
    stream = io.BytesIO()
    fig.savefig(stream, format="png", dpi=140)
    plt.close(fig)
    stream.seek(0)
    return stream
