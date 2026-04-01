"""
Single map: train labels + test predictions, three status colors (no country outline).

Dots excluded from drawing: longitude 0 and/or latitude 0 (invalid placeholders).
Status for plotting uses nearest-neighbor imputation so every drawn pump has one of three labels.

Points are drawn in a fixed random order so no category sits on top in dense areas; marker size
and alpha are shared across categories for a fair visual density.

No axes, ticks, or grid (slide-friendly). Optional legend (--no-legend to hide).

Example:
  python -m taarifa.plots.s01_pump_maps --data-dir data --submission submission_ensemble.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

LON_MIN, LON_MAX = 29.0, 41.0
LAT_MIN, LAT_MAX = -12.0, 1.0

FUNCTIONAL = "functional"
NEEDS_REPAIR = "functional needs repair"
NON_FUNCTIONAL = "non functional"
KNOWN_STATUSES = frozenset({FUNCTIONAL, NEEDS_REPAIR, NON_FUNCTIONAL})

C_FUNCTIONAL = "#2563eb"
C_REPAIR = "#ea580c"
C_REPLACE = "#b91c1c"

# Shared marker styling so overlap order (shuffle) and size do not favor one class.
SCATTER_SIZE = 3.0
SCATTER_ALPHA = 0.48
DRAW_ORDER_SEED = 42


def _invalid_gps_placeholder(lon: pd.Series, lat: pd.Series) -> pd.Series:
    lon = lon.astype(float)
    lat = lat.astype(float)
    return (lon == 0.0) | (lat == 0.0)


def _plottable_coords(df: pd.DataFrame) -> pd.Series:
    return ~_invalid_gps_placeholder(df["longitude"], df["latitude"])


def _gps_ok(lon: pd.Series, lat: pd.Series) -> pd.Series:
    lon = lon.astype(float)
    lat = lat.astype(float)
    ok = ~_invalid_gps_placeholder(lon, lat)
    ok &= (lon >= LON_MIN) & (lon <= LON_MAX)
    ok &= (lat >= LAT_MIN) & (lat <= LAT_MAX)
    return ok


def _status_known(s: pd.Series) -> pd.Series:
    return s.notna() & s.astype(str).str.strip().isin(KNOWN_STATUSES)


def load_combined_raw(data_dir: Path, submission_path: Path) -> pd.DataFrame:
    train_v = pd.read_csv(
        data_dir / "TrainingSetValues.csv",
        usecols=["id", "longitude", "latitude"],
        low_memory=False,
    )
    train_lab = pd.read_csv(data_dir / "TrainingSetLabels.csv")
    train = train_v.merge(train_lab, on="id", how="inner")

    test_v = pd.read_csv(
        data_dir / "TestSetValues.csv",
        usecols=["id", "longitude", "latitude"],
        low_memory=False,
    )
    sub = pd.read_csv(submission_path)
    if "id" not in sub.columns or "status_group" not in sub.columns:
        raise SystemExit("Submission CSV must have columns: id, status_group")
    test = test_v.merge(sub, on="id", how="inner")

    df = pd.concat([train, test], ignore_index=True)
    df["longitude"] = df["longitude"].astype(float)
    df["latitude"] = df["latitude"].astype(float)
    df["_gps_ok"] = _gps_ok(df["longitude"], df["latitude"])
    df["_status_ok"] = _status_known(df["status_group"])
    return df


def _imputed_status_nearest(df: pd.DataFrame) -> pd.Series:
    m = df["_gps_ok"] & df["_status_ok"]
    sub = df.loc[m]
    if len(sub) == 0:
        raise SystemExit("No pumps with valid GPS and known status; cannot impute.")
    xy_k = sub[["longitude", "latitude"]].to_numpy(dtype=float)
    lab_k = sub["status_group"].astype(str).str.strip().to_numpy()

    nn = NearestNeighbors(n_neighbors=1, algorithm="ball_tree")
    nn.fit(xy_k)
    xy_all = df[["longitude", "latitude"]].to_numpy(dtype=float)
    _, idx = nn.kneighbors(xy_all)
    idx = idx.ravel()
    return pd.Series(lab_k[idx], index=df.index)


def plot_single_map(
    df: pd.DataFrame,
    out_path: Path,
    *,
    dpi: int,
    show_legend: bool,
) -> None:
    imputed = _imputed_status_nearest(df)
    plot_ok = _plottable_coords(df)
    s = imputed.astype(str).str.strip()

    fig, ax = plt.subplots(figsize=(10, 11))
    fig.patch.set_facecolor("white")

    plot_df = df.loc[plot_ok].copy()
    st = s.loc[plot_df.index]
    status_to_color = {
        FUNCTIONAL: C_FUNCTIONAL,
        NEEDS_REPAIR: C_REPAIR,
        NON_FUNCTIONAL: C_REPLACE,
    }
    plot_df["_c"] = st.map(status_to_color)

    n_fun = int((st == FUNCTIONAL).sum())
    n_rep = int((st == NEEDS_REPAIR).sum())
    n_nfu = int((st == NON_FUNCTIONAL).sum())

    order = np.random.default_rng(DRAW_ORDER_SEED).permutation(len(plot_df))
    plot_df = plot_df.iloc[order]

    ax.scatter(
        plot_df["longitude"],
        plot_df["latitude"],
        c=plot_df["_c"],
        s=SCATTER_SIZE,
        alpha=SCATTER_ALPHA,
        linewidths=0,
        zorder=2,
        rasterized=True,
    )

    # Legend uses synthetic handles (single scatter has one artist).
    legend_handles = []
    for val, color, n, label_fmt in [
        (FUNCTIONAL, C_FUNCTIONAL, n_fun, "Functioning (n={:,})"),
        (NEEDS_REPAIR, C_REPAIR, n_rep, "Needs repair (n={:,})"),
        (NON_FUNCTIONAL, C_REPLACE, n_nfu, "Needs replacement (n={:,})"),
    ]:
        if n == 0:
            continue
        legend_handles.append(
            Line2D(
                [0],
                [0],
                linestyle="none",
                marker="o",
                markersize=5,
                markerfacecolor=color,
                markeredgecolor=color,
                alpha=SCATTER_ALPHA,
                label=label_fmt.format(n),
            )
        )

    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    if show_legend and legend_handles:
        ax.legend(
            handles=legend_handles,
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            fontsize=9,
            markerscale=2.5,
            frameon=True,
        )
        fig.tight_layout()
    else:
        fig.tight_layout(pad=0.2)

    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Tanzania pump map — three categories (no basemap).")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument(
        "--submission",
        type=Path,
        required=True,
        help="submission CSV: id, status_group for test rows.",
    )
    p.add_argument("--output-dir", type=Path, default=Path("maps"))
    p.add_argument("--output-name", type=str, default="pumps_map.png")
    p.add_argument("--dpi", type=int, default=200)
    p.add_argument(
        "--no-legend",
        action="store_true",
        help="Hide legend (fully clean figure).",
    )
    args = p.parse_args()
    repo = Path.cwd()
    data_dir = (repo / args.data_dir).resolve() if not args.data_dir.is_absolute() else args.data_dir.resolve()
    sub_path = (
        (repo / args.submission).resolve()
        if not args.submission.is_absolute()
        else args.submission.resolve()
    )

    df = load_combined_raw(data_dir, sub_path)
    out_dir = (repo / args.output_dir).resolve() if not args.output_dir.is_absolute() else args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / args.output_name

    plot_single_map(
        df,
        out_path,
        dpi=int(args.dpi),
        show_legend=not args.no_legend,
    )

    n_skip = (~_plottable_coords(df)).sum()
    print(f"Total pumps: {len(df):,}")
    print(f"Not drawn (lon=0 or lat=0): {n_skip:,}")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
