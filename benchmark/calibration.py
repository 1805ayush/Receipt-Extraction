from __future__ import annotations

from pathlib import Path

import matplotlib

# Non-interactive backend so this works without a display (batch scripts, CI).
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmark.metrics import reliability_bins, summary


def reliability_diagram(
    pairs: list[tuple[float, bool]],
    out_path: str | Path,
    title: str = "",
    bins: int = 10,
) -> None:
    """Bin confidence vs accuracy, draw a reliability diagram, save to PNG.

    Layout:
      Top panel  — bars showing observed accuracy per confidence bin,
                   with the diagonal (perfect calibration) overlaid.
      Bottom panel — histogram of prediction counts per bin (population).

    Empty bins are skipped visually so the diagram doesn't imply signal
    where there is none.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bs = reliability_bins(pairs, bins=bins)
    stats = summary(pairs, bins=bins)

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(6, 6),
        gridspec_kw={"height_ratios": [3, 1]},
        sharex=True,
    )

    width = 1.0 / bins
    for b in bs:
        if b.count == 0:
            continue
        ax_top.bar(
            b.midpoint, b.avg_accuracy, width=width * 0.9,
            edgecolor="black", linewidth=0.5,
            color="#4b7bd8", alpha=0.85,
        )
        ax_top.plot(
            [b.avg_confidence, b.avg_confidence],
            [b.avg_accuracy, b.avg_confidence],
            color="#d84b4b", linewidth=1.5, alpha=0.9,
        )
        # Small dot at the (avg_conf, avg_acc) point — the actual reliability
        # point being visualized. Helps when bar and confidence diverge.
        ax_top.plot(
            b.avg_confidence, b.avg_accuracy,
            marker="o", color="#d84b4b", markersize=4,
        )

    ax_top.plot([0, 1], [0, 1], linestyle="--", color="gray",
                linewidth=1, label="perfect calibration")
    ax_top.set_ylim(0, 1.02)
    ax_top.set_xlim(0, 1)
    ax_top.set_ylabel("Observed accuracy")

    header = title or "Reliability diagram"
    subtitle = (
        f"n={stats['n']}  "
        f"acc={stats['accuracy']:.3f}  "
        f"avg_conf={stats['avg_confidence']:.3f}  "
        f"ECE={stats['ece']:.3f}  "
        f"Brier={stats['brier']:.3f}"
    )
    ax_top.set_title(f"{header}\n{subtitle}", fontsize=10)
    ax_top.legend(loc="upper left", fontsize=8, frameon=False)

    # ------- bottom: population histogram -------
    for b in bs:
        if b.count == 0:
            continue
        ax_bot.bar(
            b.midpoint, b.count, width=width * 0.9,
            color="#4b7bd8", alpha=0.65, edgecolor="black", linewidth=0.5,
        )
    ax_bot.set_xlabel("Predicted confidence")
    ax_bot.set_ylabel("Count")
    ax_bot.set_xlim(0, 1)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def side_by_side_reliability(
    left: tuple[list[tuple[float, bool]], str],
    right: tuple[list[tuple[float, bool]], str],
    out_path: str | Path,
    bins: int = 10,
    suptitle: str = "",
) -> None:
    """Two reliability panels side by side.

    Used for the synthetic-vs-CORD comparison — the single most important
    figure in the writeup. Same y-axis on both so the visual gap is obvious.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)

    for ax, (pairs, title) in zip(axes, [left, right]):
        bs = reliability_bins(pairs, bins=bins)
        stats = summary(pairs, bins=bins)
        width = 1.0 / bins
        for b in bs:
            if b.count == 0:
                continue
            ax.bar(
                b.midpoint, b.avg_accuracy, width=width * 0.9,
                edgecolor="black", linewidth=0.5,
                color="#4b7bd8", alpha=0.85,
            )
            ax.plot(
                [b.avg_confidence, b.avg_confidence],
                [b.avg_accuracy, b.avg_confidence],
                color="#d84b4b", linewidth=1.5, alpha=0.9,
            )
            ax.plot(
                b.avg_confidence, b.avg_accuracy,
                marker="o", color="#d84b4b", markersize=4,
            )
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Predicted confidence")
        ax.set_title(
            f"{title}\nn={stats['n']}  acc={stats['accuracy']:.3f}  "
            f"ECE={stats['ece']:.3f}", fontsize=10,
        )
    axes[0].set_ylabel("Observed accuracy")

    if suptitle:
        fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)