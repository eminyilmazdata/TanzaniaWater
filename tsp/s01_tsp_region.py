"""
Visit routing for pumps that need attention in one region (training CSVs).

**Single tour (default):** multi-start NN, farthest insertion, optional 2-opt on the shorter
construction tour. Plots (``--plot-output``): naive single-start NN → best construction →
2-opt (red / blue / green).

**VRP (``--capacity Q`` + ``--depot-lon`` / ``--depot-lat``):** at most ``Q`` customer stops
per route; all routes start and end at the depot. **Naive:** split customers by sorted ``id``
into chunks of ``Q``, NN from depot per chunk. **Greedy:** fill routes with nearest-unassigned
to depot, then nearest to current position; reorder each route with NN from depot.
**Refined:** run 2-opt on each greedy route separately. Three-panel plot matches this story.

Usage (VRP):
  python -m tsp.s01_tsp_region --region Iringa --capacity 10 \\
    --depot-lon 35.69 --depot-lat -7.76 --two-opt \\
    --plot-output maps/vrp_Iringa.png
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EARTH_R_KM = 6371.0


def _invalid_gps(lon: pd.Series, lat: pd.Series) -> pd.Series:
    lon = lon.astype(float)
    lat = lat.astype(float)
    return (lon.abs() < 1e-6) | (lat.abs() < 1e-6)


def load_pumps(
    data_dir: Path,
    labels_path: Path,
    *,
    region: str,
    statuses: list[str],
) -> pd.DataFrame:
    v = pd.read_csv(
        data_dir / "TrainingSetValues.csv",
        usecols=["id", "region", "longitude", "latitude"],
        low_memory=False,
    )
    lab = pd.read_csv(labels_path)
    df = v.merge(lab, on="id", how="inner")
    df = df[df["region"].astype(str).str.strip() == region.strip()]
    df = df[df["status_group"].astype(str).str.strip().isin(statuses)]
    df = df[~_invalid_gps(df["longitude"], df["latitude"])]
    df = df.reset_index(drop=True)
    return df


def distance_matrix_km(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Pairwise Haversine distances in km. lon/lat in degrees."""
    lon = np.radians(lon.astype(np.float64))
    lat = np.radians(lat.astype(np.float64))
    dlon = lon[:, None] - lon[None, :]
    dlat = lat[:, None] - lat[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(
        dlon / 2.0
    ) ** 2
    c = 2 * np.arcsin(np.minimum(1.0, np.sqrt(np.clip(a, 0.0, 1.0))))
    return EARTH_R_KM * c


def tour_length(tour: list[int], D: np.ndarray) -> float:
    if len(tour) < 2:
        return 0.0
    n = len(tour)
    s = sum(D[tour[i], tour[(i + 1) % n]] for i in range(n))
    return float(s)


def nearest_neighbor_tour(D: np.ndarray, start: int) -> list[int]:
    n = D.shape[0]
    if n <= 1:
        return list(range(n))
    unvisited = set(range(n))
    unvisited.remove(start)
    tour = [start]
    while unvisited:
        last = tour[-1]
        j = min(unvisited, key=lambda x: D[last, x])
        unvisited.remove(j)
        tour.append(j)
    return tour


def multi_start_nn(D: np.ndarray, rng: np.random.Generator, n_starts: int) -> tuple[list[int], float]:
    n = D.shape[0]
    if n <= 1:
        return list(range(n)), 0.0
    n_starts = min(n_starts, n)
    starts = rng.choice(n, size=n_starts, replace=False) if n_starts < n else np.arange(n)
    best_t: list[int] = []
    best_len = math.inf
    for s in starts:
        t = nearest_neighbor_tour(D, int(s))
        L = tour_length(t, D)
        if L < best_len:
            best_len = L
            best_t = t
    return best_t, best_len


def farthest_insertion_tour(D: np.ndarray) -> tuple[list[int], float]:
    """Greedy farthest-insertion heuristic for symmetric TSP."""
    n = D.shape[0]
    if n <= 1:
        return list(range(n)), 0.0
    if n == 2:
        t = [0, 1]
        return t, tour_length(t, D)

    # Start with the pair of points with maximum distance (ignore diagonal)
    D2 = D.copy()
    np.fill_diagonal(D2, -1.0)
    i, j = np.unravel_index(np.argmax(D2), D2.shape)
    tour = [int(i), int(j)]
    in_tour = set(tour)

    while len(tour) < n:
        # Point k not in tour maximizing min distance to any node on tour
        best_k = -1
        best_min_d = -1.0
        for k in range(n):
            if k in in_tour:
                continue
            md = min(D[k, t] for t in tour)
            if md > best_min_d:
                best_min_d = md
                best_k = k
        assert best_k >= 0

        # Insert best_k between consecutive nodes (a,b) minimizing marginal cost
        best_pos = 0
        best_delta = math.inf
        m = len(tour)
        for pos in range(m):
            a = tour[pos]
            b = tour[(pos + 1) % m]
            delta = D[a, best_k] + D[best_k, b] - D[a, b]
            if delta < best_delta:
                best_delta = delta
                best_pos = pos + 1
        tour.insert(best_pos, best_k)
        in_tour.add(best_k)

    return tour, tour_length(tour, D)


def two_opt_once(tour: list[int], D: np.ndarray) -> tuple[list[int], bool]:
    """First-improving 2-opt move (symmetric TSP). Reverses segment (i+1)..j when beneficial."""
    n = len(tour)
    if n < 4:
        return tour, False
    t = tour
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            a, b = t[i], t[(i + 1) % n]
            c, d = t[j], t[(j + 1) % n]
            delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]
            if delta < -1e-9:
                new_t = t[: i + 1] + t[i + 1 : j + 1][::-1] + t[j + 1 :]
                return new_t, True
    return tour, False


def two_opt_full(tour: list[int], D: np.ndarray, max_passes: int) -> tuple[list[int], float]:
    t = tour[:]
    for _ in range(max_passes):
        t, imp = two_opt_once(t, D)
        if not imp:
            break
    return t, tour_length(t, D)


def _dist_to_points(lon: np.ndarray, lat: np.ndarray, plon: float, plat: float) -> np.ndarray:
    """Haversine km from ``(plon, plat)`` to each row of lon/lat."""
    lon = np.radians(lon.astype(np.float64))
    lat = np.radians(lat.astype(np.float64))
    plon_r = math.radians(plon)
    plat_r = math.radians(plat)
    dlon = lon - plon_r
    dlat = lat - plat_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(plat_r) * np.cos(lat) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.minimum(1.0, np.sqrt(np.clip(a, 0.0, 1.0))))
    return EARTH_R_KM * c


def _local_D_with_depot(
    depot_lon: float,
    depot_lat: float,
    global_indices: list[int],
    lon: np.ndarray,
    lat: np.ndarray,
) -> np.ndarray:
    """Distance matrix: index 0 = depot, 1..k = customers in ``global_indices`` order."""
    k = len(global_indices)
    if k == 0:
        return np.zeros((1, 1))
    lo = np.concatenate((np.array([depot_lon], dtype=np.float64), lon[np.array(global_indices, dtype=int)]))
    la = np.concatenate((np.array([depot_lat], dtype=np.float64), lat[np.array(global_indices, dtype=int)]))
    return distance_matrix_km(lo, la)


def nn_order_from_depot(
    global_indices: list[int],
    depot_lon: float,
    depot_lat: float,
    lon: np.ndarray,
    lat: np.ndarray,
) -> list[int]:
    """Visit order (global indices) for NN starting at depot, visiting exactly those stops."""
    if not global_indices:
        return []
    Dloc = _local_D_with_depot(depot_lon, depot_lat, global_indices, lon, lat)
    tour_loc = nearest_neighbor_tour(Dloc, 0)
    return [global_indices[i - 1] for i in tour_loc[1:]]


def route_cycle_length_depot(
    visit_order_global: list[int],
    depot_lon: float,
    depot_lat: float,
    lon: np.ndarray,
    lat: np.ndarray,
) -> float:
    """Closed tour depot → customers in order → depot."""
    if not visit_order_global:
        return 0.0
    Dloc = _local_D_with_depot(depot_lon, depot_lat, visit_order_global, lon, lat)
    k = len(visit_order_global)
    tour_loc = list(range(k + 1))
    return tour_length(tour_loc, Dloc)


def vrp_total_km(
    routes: list[list[int]],
    depot_lon: float,
    depot_lat: float,
    lon: np.ndarray,
    lat: np.ndarray,
) -> float:
    return sum(
        route_cycle_length_depot(r, depot_lon, depot_lat, lon, lat) for r in routes if r
    )


def two_opt_route_from_depot(
    visit_order_global: list[int],
    depot_lon: float,
    depot_lat: float,
    lon: np.ndarray,
    lat: np.ndarray,
    max_passes: int,
) -> tuple[list[int], float]:
    """2-opt on the cycle depot → stops → depot (local node 0 = depot)."""
    if len(visit_order_global) < 2:
        return visit_order_global, route_cycle_length_depot(
            visit_order_global, depot_lon, depot_lat, lon, lat
        )
    Dloc = _local_D_with_depot(depot_lon, depot_lat, visit_order_global, lon, lat)
    k = len(visit_order_global)
    tour_loc = list(range(k + 1))
    new_loc, _ = two_opt_full(tour_loc, Dloc, max_passes)
    if new_loc[0] != 0:
        idx0 = new_loc.index(0)
        new_loc = new_loc[idx0:] + new_loc[:idx0]
    out_global = [visit_order_global[i - 1] for i in new_loc[1:]]
    L = tour_length(new_loc, Dloc)
    return out_global, float(L)


def vrp_partition_naive_id_chunks(
    df: pd.DataFrame,
    lon: np.ndarray,
    lat: np.ndarray,
    capacity: int,
    depot_lon: float,
    depot_lat: float,
) -> list[list[int]]:
    """Split customers into consecutive chunks by sorted id; order each route with NN from depot."""
    order = np.argsort(df["id"].values.astype(np.int64))
    routes: list[list[int]] = []
    n = len(order)
    for i in range(0, n, capacity):
        chunk = order[i : i + capacity].tolist()
        routes.append(nn_order_from_depot(chunk, depot_lon, depot_lat, lon, lat))
    return routes


def vrp_partition_greedy(
    D: np.ndarray,
    dist_depot: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    capacity: int,
    depot_lon: float,
    depot_lat: float,
) -> list[list[int]]:
    """
    Fill routes: each new route starts with the unassigned pump nearest the depot; then
    repeatedly add the pump nearest the current position until the route has ``capacity``
    stops. Reorder each route with NN from depot on that subset.
    """
    n = D.shape[0]
    unassigned = set(range(n))
    routes_raw: list[list[int]] = []
    while unassigned:
        route: list[int] = []
        first = min(unassigned, key=lambda j: dist_depot[j])
        route.append(first)
        unassigned.remove(first)
        while len(route) < capacity and unassigned:
            last = route[-1]
            nxt = min(unassigned, key=lambda x: D[last, x])
            route.append(nxt)
            unassigned.remove(nxt)
        routes_raw.append(route)
    return [
        nn_order_from_depot(r, depot_lon, depot_lat, lon, lat) for r in routes_raw if r
    ]


def refine_vrp_routes(
    routes: list[list[int]],
    depot_lon: float,
    depot_lat: float,
    lon: np.ndarray,
    lat: np.ndarray,
    max_passes: int,
) -> list[list[int]]:
    out: list[list[int]] = []
    for r in routes:
        if not r:
            continue
        r2, _ = two_opt_route_from_depot(r, depot_lon, depot_lat, lon, lat, max_passes)
        out.append(r2)
    return out


def run_pipeline_vrp(
    df: pd.DataFrame,
    lon: np.ndarray,
    lat: np.ndarray,
    D: np.ndarray,
    *,
    capacity: int,
    depot_lon: float,
    depot_lat: float,
    two_opt_passes: int,
) -> dict[str, tuple[list[list[int]], float]]:
    """Multi-route VRP: naive id chunks vs greedy partition vs 2-opt on greedy routes."""
    dist_depot = _dist_to_points(lon, lat, depot_lon, depot_lat)
    out: dict[str, tuple[list[list[int]], float]] = {}

    naive_routes = vrp_partition_naive_id_chunks(df, lon, lat, capacity, depot_lon, depot_lat)
    out["vrp_naive"] = (naive_routes, vrp_total_km(naive_routes, depot_lon, depot_lat, lon, lat))

    greedy_routes = vrp_partition_greedy(
        D, dist_depot, lon, lat, capacity, depot_lon, depot_lat
    )
    out["vrp_greedy"] = (greedy_routes, vrp_total_km(greedy_routes, depot_lon, depot_lat, lon, lat))

    if two_opt_passes > 0:
        refined = refine_vrp_routes(
            greedy_routes, depot_lon, depot_lat, lon, lat, two_opt_passes
        )
        out["vrp_refined"] = (refined, vrp_total_km(refined, depot_lon, depot_lat, lon, lat))
    return out


def _polyline_closed(lon: np.ndarray, lat: np.ndarray, tour: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Lon/lat arrays for drawing the closed tour (duplicate first at end)."""
    if len(tour) < 2:
        return np.array([]), np.array([])
    xs = lon[np.array(tour, dtype=int)]
    ys = lat[np.array(tour, dtype=int)]
    return np.append(xs, xs[0]), np.append(ys, ys[0])


def _best_pair(
    results: dict[str, tuple[list[int], float]],
    keys: list[str],
) -> tuple[list[int], float, str]:
    best_t: list[int] = []
    best_L = math.inf
    best_k = ""
    for k in keys:
        if k not in results:
            continue
        t, L = results[k]
        if L < best_L:
            best_L = L
            best_t = t
            best_k = k
    return best_t, best_L, best_k


def save_tour_figure(
    lon: np.ndarray,
    lat: np.ndarray,
    *,
    out_path: Path,
    region: str,
    results: dict[str, tuple[list[int], float]],
    two_opt_used: bool,
    naive_start_idx: int,
    dpi: int = 140,
) -> None:
    """
    Three panels with ``--two-opt``: naive single-start NN → best construction heuristic →
    2-opt on that best construction tour. Two panels without ``--two-opt``: naive vs best
    construction. Points are identical in all panels; only the tour (edge order) changes.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bad_t, bad_L, _ = _best_pair(results, ["single_start_nn"])
    good_t, good_L, good_name = _best_pair(results, ["multi_start_nn", "farthest_insertion"])

    if two_opt_used:
        ref_t, ref_L, _ = _best_pair(results, ["refined_best_construction"])
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True)
        tours = (bad_t, good_t, ref_t)
        lengths = (bad_L, good_L, ref_L)
        titles = (
            f"Naive greedy NN\nsingle start (row index {naive_start_idx})  ·  {bad_L:,.1f} km",
            f"Best construction heuristic\n{good_name}  ·  {good_L:,.1f} km",
            f"2-opt local search\non best construction tour  ·  {ref_L:,.1f} km",
        )
        line_colors = ("#b91c1c", "#2563eb", "#16a34a")
        for ax, tour, _L, title, lc in zip(axes, tours, lengths, titles, line_colors, strict=True):
            ax.scatter(lon, lat, c="#64748b", s=10, alpha=0.82, zorder=2)
            xs, ys = _polyline_closed(lon, lat, tour)
            ax.plot(xs, ys, c=lc, lw=1.25, alpha=0.9, zorder=1)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            ax.set_title(title, fontsize=9.5)
            ax.grid(True, alpha=0.22)
        fig.suptitle(
            f"{region} — TSP: baseline vs heuristics vs local search (repair / replace pumps)",
            fontsize=11.5,
            y=1.02,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
        line_colors = ("#b91c1c", "#2563eb")
        titles = (
            f"Naive greedy NN\nsingle start (index {naive_start_idx})  ·  {bad_L:,.1f} km",
            f"Best construction heuristic\n{good_name}  ·  {good_L:,.1f} km",
        )
        for ax, tour, title, lc in zip(
            axes,
            (bad_t, good_t),
            titles,
            line_colors,
            strict=True,
        ):
            ax.scatter(lon, lat, c="#64748b", s=11, alpha=0.82, zorder=2)
            xs, ys = _polyline_closed(lon, lat, tour)
            ax.plot(xs, ys, c=lc, lw=1.25, alpha=0.9, zorder=1)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            ax.set_title(title, fontsize=10)
            ax.grid(True, alpha=0.22)
        fig.suptitle(
            f"{region} — add --two-opt for a third panel (local search)",
            fontsize=11,
            y=1.02,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)


def _plot_vrp_routes_on_ax(
    ax,
    lon: np.ndarray,
    lat: np.ndarray,
    depot_lon: float,
    depot_lat: float,
    routes: list[list[int]],
    title: str,
) -> None:
    ax.scatter(lon, lat, c="#64748b", s=9, alpha=0.78, zorder=2)
    ax.scatter([depot_lon], [depot_lat], c="#0f172a", s=120, marker="*", zorder=5, label="Depot")
    cmap = plt.get_cmap("tab10")
    for ri, r in enumerate(routes):
        if not r:
            continue
        c = cmap(ri % 10)
        lx = np.concatenate([[depot_lon], lon[np.array(r, dtype=int)], [depot_lon]])
        ly = np.concatenate([[depot_lat], lat[np.array(r, dtype=int)], [depot_lat]])
        ax.plot(lx, ly, c=c, lw=1.15, alpha=0.9, zorder=1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title, fontsize=9.5)
    ax.grid(True, alpha=0.2)


def save_vrp_figure(
    lon: np.ndarray,
    lat: np.ndarray,
    depot_lon: float,
    depot_lat: float,
    *,
    out_path: Path,
    region: str,
    capacity: int,
    results: dict[str, tuple[list[list[int]], float]],
    two_opt_used: bool,
    dpi: int = 140,
) -> None:
    """Three panels: naive id-chunk routes → greedy capacity routes → 2-opt on each greedy route."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    naive_r, naive_L = results["vrp_naive"]
    greedy_r, greedy_L = results["vrp_greedy"]

    if two_opt_used:
        ref_r, ref_L = results["vrp_refined"]
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True)
        titles = (
            f"Naive baseline\nid-order chunks ({capacity}/route) + NN/depot  ·  {naive_L:,.1f} km",
            f"Greedy construction\nnearest-depot fill + NN/order  ·  {greedy_L:,.1f} km",
            f"2-opt per route\non greedy partition  ·  {ref_L:,.1f} km",
        )
        for ax, routes, title in zip(axes, (naive_r, greedy_r, ref_r), titles, strict=True):
            _plot_vrp_routes_on_ax(ax, lon, lat, depot_lon, depot_lat, routes, title)
        fig.suptitle(
            f"{region} — VRP: ≤{capacity} stops/route, common depot (repair / replace pumps)",
            fontsize=11.3,
            y=1.02,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
        titles = (
            f"Naive: id-order chunks + NN/depot\n{naive_L:,.1f} km",
            f"Greedy partition + NN/depot\n{greedy_L:,.1f} km",
        )
        for ax, routes, title in zip(axes, (naive_r, greedy_r), titles, strict=True):
            _plot_vrp_routes_on_ax(ax, lon, lat, depot_lon, depot_lat, routes, title)
        fig.suptitle(
            f"{region} — VRP (≤{capacity}/route) — add --two-opt for 2-opt panel",
            fontsize=11,
            y=1.02,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)


def run_pipeline(
    D: np.ndarray,
    rng: np.random.Generator,
    *,
    nn_starts: int,
    two_opt_passes: int,
    naive_start_idx: int,
) -> dict[str, tuple[list[int], float]]:
    out: dict[str, tuple[list[int], float]] = {}
    n = D.shape[0]
    if n <= 1:
        out["single_start_nn"] = (list(range(n)), 0.0)
    else:
        start = int(naive_start_idx) % n
        naive_t = nearest_neighbor_tour(D, start)
        out["single_start_nn"] = (naive_t, tour_length(naive_t, D))

    nn_t, nn_L = multi_start_nn(D, rng, nn_starts)
    out["multi_start_nn"] = (nn_t, nn_L)

    fi_t, fi_L = farthest_insertion_tour(D)
    out["farthest_insertion"] = (fi_t, fi_L)

    if two_opt_passes > 0:
        nn2, nn2L = two_opt_full(nn_t, D, two_opt_passes)
        fi2, fi2L = two_opt_full(fi_t, D, two_opt_passes)
        out["multi_start_nn_2opt"] = (nn2, nn2L)
        out["farthest_insertion_2opt"] = (fi2, fi2L)
        # 2-opt applied to whichever construction tour was shorter (research pipeline).
        win_t = nn_t if nn_L <= fi_L else fi_t
        ref_t, ref_L = two_opt_full(win_t, D, two_opt_passes)
        out["refined_best_construction"] = (ref_t, ref_L)
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description="TSP-style routing for pumps in one region (heuristics + optional 2-opt)."
    )
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument(
        "--labels",
        type=Path,
        default=Path("data/TrainingSetLabels.csv"),
        help="Training labels CSV (id, status_group).",
    )
    p.add_argument(
        "--region",
        type=str,
        required=True,
        help="Exact ``region`` string from TrainingSetValues (e.g. Iringa).",
    )
    p.add_argument(
        "--statuses",
        type=str,
        default="functional needs repair,non functional",
        help="Comma-separated status_group values to include (repair / replace).",
    )
    p.add_argument(
        "--max-points",
        type=int,
        default=None,
        help="Subsample at random to at most this many pumps (for quick tests).",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--nn-starts",
        type=int,
        default=40,
        help="Number of random starting cities for multi-start nearest neighbor.",
    )
    p.add_argument(
        "--two-opt",
        action="store_true",
        help="Run 2-opt local search on NN and farthest-insertion tours.",
    )
    p.add_argument(
        "--two-opt-passes",
        type=int,
        default=500,
        help="Max full 2-opt sweeps per tour (stops when no improvement).",
    )
    p.add_argument(
        "--export-order",
        type=Path,
        default=None,
        help="Write CSV (id, visit_order, longitude, latitude) for the best tour found.",
    )
    p.add_argument(
        "--plot-output",
        type=Path,
        default=None,
        help="Save PNG: 3 panels with --two-opt (naive NN → best construction → 2-opt on winner); "
        "2 panels without (naive vs best construction).",
    )
    p.add_argument(
        "--plot-dpi",
        type=int,
        default=140,
        help="DPI for --plot-output.",
    )
    p.add_argument(
        "--naive-nn-start",
        type=int,
        default=0,
        help="Row index (0..n-1) for naive single-start nearest neighbor — weak baseline tour.",
    )
    p.add_argument(
        "--capacity",
        type=int,
        default=None,
        metavar="Q",
        help="If set, VRP mode: at most Q customer stops per route from depot (requires --depot-lon/--depot-lat).",
    )
    p.add_argument(
        "--depot-lon",
        type=float,
        default=None,
        help="Depot longitude (degrees). Required with --capacity.",
    )
    p.add_argument(
        "--depot-lat",
        type=float,
        default=None,
        help="Depot latitude (degrees). Required with --capacity.",
    )
    args = p.parse_args()
    repo = Path.cwd()
    data_dir = (repo / args.data_dir).resolve() if not args.data_dir.is_absolute() else args.data_dir
    labels_path = (repo / args.labels).resolve() if not args.labels.is_absolute() else args.labels

    statuses = [s.strip() for s in args.statuses.split(",") if s.strip()]
    df = load_pumps(data_dir, labels_path, region=args.region, statuses=statuses)
    if len(df) == 0:
        raise SystemExit("No pumps after filters; check region name and statuses.")

    rng = np.random.default_rng(args.seed)
    if args.max_points is not None and len(df) > args.max_points:
        df = df.sample(n=int(args.max_points), random_state=rng).reset_index(drop=True)

    lon = df["longitude"].to_numpy()
    lat = df["latitude"].to_numpy()
    D = distance_matrix_km(lon, lat)

    vrp_mode = args.capacity is not None
    if vrp_mode:
        if int(args.capacity) < 1:
            raise SystemExit("--capacity must be >= 1")
        if args.depot_lon is None or args.depot_lat is None:
            raise SystemExit("VRP mode requires --depot-lon and --depot-lat (all routes start/end here).")
        depot_lon = float(args.depot_lon)
        depot_lat = float(args.depot_lat)
        results_vrp = run_pipeline_vrp(
            df,
            lon,
            lat,
            D,
            capacity=int(args.capacity),
            depot_lon=depot_lon,
            depot_lat=depot_lat,
            two_opt_passes=int(args.two_opt_passes) if args.two_opt else 0,
        )
        print(f"Region={args.region!r}  n={len(df)}  statuses={statuses}  [VRP mode]")
        print(
            f"Depot=({depot_lon:.5f}, {depot_lat:.5f})  capacity={args.capacity} stops/route\n"
        )
        print("Total driving distance (km, all routes, depot → … → depot):\n")
        for key in ("vrp_naive", "vrp_greedy", "vrp_refined"):
            if key not in results_vrp:
                continue
            routes, L = results_vrp[key]
            label = {
                "vrp_naive": "vrp_naive (id-order chunks + NN/depot)",
                "vrp_greedy": "vrp_greedy (nearest-depot fill + NN/order)",
                "vrp_refined": "vrp_refined (2-opt each greedy route)",
            }[key]
            n_routes = len([r for r in routes if r])
            print(f"  {label:48s}  {L:,.2f} km  ({n_routes} routes)")

        best_name = ""
        best_L = math.inf
        for name, (_routes, L) in results_vrp.items():
            if L < best_L:
                best_L = L
                best_name = name
        print(f"\nShortest total distance: {best_name}  ({best_L:,.2f} km)")

        if args.plot_output is not None:
            plot_path = (
                (repo / args.plot_output).resolve()
                if not args.plot_output.is_absolute()
                else args.plot_output.resolve()
            )
            save_vrp_figure(
                lon,
                lat,
                depot_lon,
                depot_lat,
                out_path=plot_path,
                region=args.region,
                capacity=int(args.capacity),
                results=results_vrp,
                two_opt_used=bool(args.two_opt),
                dpi=int(args.plot_dpi),
            )
            print(f"Wrote plot {plot_path}")

        if args.export_order is not None:
            export_key = "vrp_refined" if args.two_opt and "vrp_refined" in results_vrp else "vrp_greedy"
            routes_exp, _ = results_vrp[export_key]
            rows: list[dict] = []
            gseq = 0
            for rid, route in enumerate(routes_exp, start=1):
                for stop_in_route, node_i in enumerate(route, start=1):
                    gseq += 1
                    r = df.iloc[node_i]
                    rows.append(
                        {
                            "route_id": rid,
                            "stop_in_route": stop_in_route,
                            "global_visit_order": gseq,
                            "id": int(r["id"]),
                            "longitude": float(r["longitude"]),
                            "latitude": float(r["latitude"]),
                        }
                    )
            out_df = pd.DataFrame(rows)
            outp = (repo / args.export_order).resolve() if not args.export_order.is_absolute() else args.export_order
            outp.parent.mkdir(parents=True, exist_ok=True)
            out_df.to_csv(outp, index=False)
            print(f"Wrote {outp} ({export_key})")
        return

    results = run_pipeline(
        D,
        rng,
        nn_starts=int(args.nn_starts),
        two_opt_passes=int(args.two_opt_passes) if args.two_opt else 0,
        naive_start_idx=int(args.naive_nn_start),
    )

    print(f"Region={args.region!r}  n={len(df)}  statuses={statuses}")
    print("Tour length (km, closed loop / return to start):\n")
    print_order = [
        "single_start_nn",
        "multi_start_nn",
        "farthest_insertion",
        "multi_start_nn_2opt",
        "farthest_insertion_2opt",
        "refined_best_construction",
    ]
    for key in print_order:
        if key in results:
            L = results[key][1]
            label = key
            if key == "single_start_nn":
                label = f"{key} (naive baseline)"
            elif key == "refined_best_construction":
                label = f"{key} (2-opt on winning construction)"
            print(f"  {label:42s}  {L:,.2f} km")

    best_name = ""
    best_L = math.inf
    best_tour: list[int] = []
    for name, (tour, L) in results.items():
        if L < best_L:
            best_L = L
            best_name = name
            best_tour = tour

    print(f"\nShortest tour overall: {best_name}  ({best_L:,.2f} km)")
    if args.two_opt and best_name != "refined_best_construction":
        print(
            "  (Third plot panel is 2-opt on the shorter construction tour only; "
            "another tour can beat it after 2-opt — see table above.)"
        )

    if args.plot_output is not None:
        plot_path = (
            (repo / args.plot_output).resolve()
            if not args.plot_output.is_absolute()
            else args.plot_output.resolve()
        )
        save_tour_figure(
            lon,
            lat,
            out_path=plot_path,
            region=args.region,
            results=results,
            two_opt_used=bool(args.two_opt),
            naive_start_idx=int(args.naive_nn_start) % max(len(df), 1),
            dpi=int(args.plot_dpi),
        )
        print(f"Wrote plot {plot_path}")

    if args.export_order is not None:
        rows = []
        for visit_idx, node_i in enumerate(best_tour):
            r = df.iloc[node_i]
            rows.append(
                {
                    "visit_order": visit_idx + 1,
                    "id": int(r["id"]),
                    "longitude": float(r["longitude"]),
                    "latitude": float(r["latitude"]),
                }
            )
        out_df = pd.DataFrame(rows)
        outp = (repo / args.export_order).resolve() if not args.export_order.is_absolute() else args.export_order
        outp.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(outp, index=False)
        print(f"Wrote {outp}")


if __name__ == "__main__":
    main()
