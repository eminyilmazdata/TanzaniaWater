"""Shared OOF loading and deterministic simplex grid search for small blends."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def load_manifest(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))


def load_oof_proba(run_dir: Path) -> pd.DataFrame:
    return pd.read_csv(run_dir / "oof_proba.csv")


def load_oof_stack(
    run_dirs: list[Path],
    labels_path: Path,
) -> tuple[np.ndarray, np.ndarray, list[str], list[Any]]:
    """
    Returns
    -------
    P : ndarray, shape (k, n, K)
    y_true : ndarray, shape (n,)
    proba_cols : list[str]
    ids : list
    """
    manifests = [load_manifest(d) for d in run_dirs]
    ref = manifests[0]
    proba_cols = ref["proba_columns"]
    class_names = ref["class_names"]
    name_to_idx = {c: j for j, c in enumerate(class_names)}

    for i, m in enumerate(manifests[1:], 1):
        if m["class_names"] != ref["class_names"]:
            raise ValueError(f"class_names mismatch: run 0 vs {i}")
        if m["proba_columns"] != ref["proba_columns"]:
            raise ValueError(f"proba_columns mismatch: run 0 vs {i}")

    labels = pd.read_csv(labels_path)
    y_series = labels.set_index("id")["status_group"]
    y_encoded = y_series.map(name_to_idx)

    oof0 = load_oof_proba(run_dirs[0])
    ids = oof0["id"].tolist()
    y_aligned = y_encoded.reindex(ids)
    if y_aligned.isna().any():
        raise ValueError("Some OOF ids missing from labels CSV.")
    y_true = y_aligned.values.astype(np.int64)

    k = len(run_dirs)
    K = len(proba_cols)
    blocks: list[np.ndarray] = []
    for d in run_dirs:
        df = load_oof_proba(d).set_index("id").reindex(ids)
        if df[proba_cols].isna().any().any():
            raise ValueError(f"oof_proba id mismatch in {d}")
        blocks.append(
            np.column_stack([df[c].values.astype(np.float64) for c in proba_cols])
        )
    P = np.stack(blocks, axis=0)
    assert P.shape == (k, len(ids), K)
    return P, y_true, list(proba_cols), ids


def oof_accuracy_from_blend(blended: np.ndarray, y_true: np.ndarray) -> float:
    pred = np.argmax(blended, axis=1)
    return float((pred == y_true).mean())


def blend_from_weights(P: np.ndarray, w: list[float] | np.ndarray) -> np.ndarray:
    w_arr = np.asarray(w, dtype=np.float64)
    return np.tensordot(w_arr, P, axes=(0, 0))


def grid_search_simplex_k3(
    P: np.ndarray,
    y_true: np.ndarray,
    step: float,
) -> tuple[float, list[float]]:
    """Exhaustive grid on {w0,w1,w2 >= 0, sum=1} with given step on w0 and w1."""
    if P.shape[0] != 3:
        raise ValueError("P must have shape (3, n, K)")
    best = -1.0
    best_w = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    st = float(step)
    w0_vals = np.arange(0.0, 1.0 + st / 2, st)
    for w0 in w0_vals:
        w1_max = 1.0 - w0
        w1_vals = np.arange(0.0, w1_max + st / 2, st)
        for w1 in w1_vals:
            w2 = 1.0 - w0 - w1
            if w2 < -1e-12:
                continue
            w = [float(w0), float(w1), float(max(0.0, w2))]
            s = sum(w)
            w = [x / s for x in w]
            blend = blend_from_weights(P, w)
            sc = oof_accuracy_from_blend(blend, y_true)
            if sc > best:
                best = sc
                best_w = w
    return best, best_w


def dirichlet_refine_kn(
    P: np.ndarray,
    y_true: np.ndarray,
    *,
    n_samples: int,
    seed: int,
) -> tuple[float, list[float]]:
    """Random search on the (k-1)-simplex; useful for k >= 4 when grid is too large."""
    k = P.shape[0]
    rng = np.random.default_rng(seed)
    best = -1.0
    best_w = (np.ones(k) / k).tolist()
    for _ in range(int(n_samples)):
        w = rng.dirichlet(np.ones(k)).tolist()
        blend = blend_from_weights(P, w)
        sc = oof_accuracy_from_blend(blend, y_true)
        if sc > best:
            best = sc
            best_w = [float(x) for x in w]
    return best, best_w
