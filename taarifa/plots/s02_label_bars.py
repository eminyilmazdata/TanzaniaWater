"""
Bar chart of status_group counts (training labels or optional submission CSV).

Example:
  python -m taarifa.plots.s02_label_bars --data-dir data
  python -m taarifa.plots.s02_label_bars --submission submission_ensemble.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

FUNCTIONAL = "functional"
NEEDS_REPAIR = "functional needs repair"
NON_FUNCTIONAL = "non functional"

LABEL_ORDER = [FUNCTIONAL, NEEDS_REPAIR, NON_FUNCTIONAL]
DISPLAY_NAMES = {
    FUNCTIONAL: "Functional",
    NEEDS_REPAIR: "Functional needs repair",
    NON_FUNCTIONAL: "Non functional",
}
COLORS = ["#2563eb", "#ea580c", "#b91c1c"]


def _ordered_counts(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    vc = s.value_counts()
    return vc.reindex(LABEL_ORDER).fillna(0).astype(int)


def plot_bar_chart(counts: pd.Series, out_path: Path, *, title: str | None, dpi: int) -> None:
    names = [DISPLAY_NAMES[k] for k in LABEL_ORDER]
    vals = [int(counts[k]) for k in LABEL_ORDER]

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("white")
    bars = ax.bar(names, vals, color=COLORS, edgecolor="white", linewidth=0.8)
    ax.set_ylabel("Count")
    if title:
        ax.set_title(title)
    ax.bar_label(bars, fmt="{:,}", padding=3, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=15, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Bar chart of functional / needs repair / non functional counts.")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="CSV with status_group (default: <data-dir>/TrainingSetLabels.csv).",
    )
    p.add_argument(
        "--submission",
        type=Path,
        default=None,
        help="If set, plot counts from this submission CSV instead of training labels.",
    )
    p.add_argument("--output-dir", type=Path, default=Path("maps"))
    p.add_argument("--output-name", type=str, default="label_bar_chart.png")
    p.add_argument("--dpi", type=int, default=200)
    p.add_argument("--title", type=str, default=None)
    args = p.parse_args()

    repo = Path.cwd()
    data_dir = (repo / args.data_dir).resolve() if not args.data_dir.is_absolute() else args.data_dir.resolve()

    if args.submission is not None:
        sub_path = (
            (repo / args.submission).resolve()
            if not args.submission.is_absolute()
            else args.submission.resolve()
        )
        df = pd.read_csv(sub_path, usecols=["status_group"], low_memory=False)
        counts = _ordered_counts(df["status_group"])
        title = args.title if args.title is not None else f"Test predictions — {sub_path.name}"
    else:
        if args.labels is None:
            labels_path = data_dir / "TrainingSetLabels.csv"
        else:
            labels_path = (
                (repo / args.labels).resolve()
                if not args.labels.is_absolute()
                else args.labels.resolve()
            )
        df = pd.read_csv(labels_path, usecols=["status_group"], low_memory=False)
        counts = _ordered_counts(df["status_group"])
        title = args.title if args.title is not None else "Training set — status_group"

    out_dir = (repo / args.output_dir).resolve() if not args.output_dir.is_absolute() else args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / args.output_name

    plot_bar_chart(counts, out_path, title=title, dpi=int(args.dpi))

    for k in LABEL_ORDER:
        print(f"  {DISPLAY_NAMES[k]}: {int(counts[k]):,}")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
