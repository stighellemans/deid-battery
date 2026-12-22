"""Render aggregate Dutch recall-redaction tradeoffs without access to source records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

LABELS = {
    "synthetic": ("Synthetic-trained", "#007669", "o"),
    "uza": ("Hospital-trained", "#994610", "s"),
}


def render(report, site):
    fig = Figure(figsize=(10, 6.6), facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.105, 0.195, 0.85, 0.58])
    fig.text(
        0.055,
        0.923,
        "Recall versus non-PII redaction",
        fontsize=21,
        weight="bold",
        color="#172d40",
    )
    mode = "with metadata" if report["mode"] == "meta" else "without metadata"
    fig.text(
        0.055,
        0.864,
        f"{site}  ·  {report['documents']} notes  ·  Post-processing {mode}",
        color="#3f5060",
        fontsize=12,
    )
    handles = []
    for name, points in report["curves"].items():
        label, color, marker = LABELS[name]
        x, y = [], []
        for point in points:
            rates = point["rates"]
            recall = rates["core_pii_recall"]
            redaction = rates["non_pii_redaction_rate"]
            x.append(redaction["estimate"])
            y.append(recall["estimate"])
            if point["shift"] == 0:
                ax.scatter(
                    x[-1],
                    y[-1],
                    marker=marker,
                    s=160,
                    facecolor="white",
                    edgecolor=color,
                    lw=2,
                    zorder=4,
                )
                ax.scatter(x[-1], y[-1], marker=marker, s=36, color=color, zorder=5)
        ax.plot(x, y, marker=marker, color=color, markersize=5, lw=2, zorder=3)
        handles.append(Line2D([], [], label=label, color=color, marker=marker, lw=2))
    handles.append(
        Line2D(
            [],
            [],
            label="Original setting",
            color="#324453",
            marker="o",
            mfc="white",
            ls="",
            ms=9,
            mew=1.6,
        )
    )
    ax.legend(
        handles=handles,
        ncol=3,
        loc="lower left",
        bbox_to_anchor=(0, 1.005),
        frameon=False,
        borderaxespad=0,
    )
    ax.set_xlabel("Non-PII characters redacted", labelpad=9, fontsize=11)
    ax.set_ylabel("Core PII recall", labelpad=9, fontsize=11)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=2))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.margins(x=0.06, y=0.08)
    ax.spines[:].set_visible(False)
    ax.grid(color="#e0e7eb")
    ax.tick_params(length=0, pad=7, colors="#34495b")
    fig.text(
        0.055,
        0.047,
        "Each marker is one measured setting. Lines follow the threshold sweep. Both axes use a restricted range.",
        fontsize=10,
        color="#495a66",
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("curve", type=Path)
    parser.add_argument(
        "--site", choices=("synthetic", "primary-care", "hospital"), required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.curve.read_text())
    if report["analysis"] != "descriptive" or args.output.suffix.lower() not in {
        ".pdf",
        ".png",
    }:
        parser.error("Provide a descriptive curve and a new PDF or PNG destination")
    site = {
        "synthetic": "Dutch synthetic benchmark",
        "primary-care": "Primary care",
        "hospital": "Hospital",
    }
    fig = render(report, site[args.site])
    with args.output.open("xb") as f:
        fig.savefig(f, format=args.output.suffix[1:].lower(), dpi=160)


if __name__ == "__main__":
    main()
