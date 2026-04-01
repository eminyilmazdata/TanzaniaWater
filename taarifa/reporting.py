"""Human-readable metrics and diagnostics for a single run."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix


def write_run_diagnostics(
    output_dir: Path,
    *,
    oof_classification_rate: float,
    y_true_labels: np.ndarray,
    oof_pred_labels: np.ndarray,
    class_names: np.ndarray,
    train_ids: pd.Series,
    test_pred_labels: np.ndarray,
    submission_path: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    report = classification_report(
        y_true_labels,
        oof_pred_labels,
        labels=class_names.tolist(),
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(y_true_labels, oof_pred_labels, labels=class_names)
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_df.index.name = "true \\ pred"

    oof_df = pd.DataFrame(
        {
            "id": train_ids.values,
            "status_group_true": y_true_labels,
            "status_group_pred": oof_pred_labels,
            "correct": y_true_labels == oof_pred_labels,
        }
    )

    test_counts = (
        pd.Series(test_pred_labels, name="count")
        .value_counts()
        .rename_axis("status_group")
        .reset_index()
    )
    test_counts["fraction"] = (test_counts["count"] / test_counts["count"].sum()).round(4)

    summary_lines = [
        "Waterpoint model — out-of-fold (5-fold stratified) results",
        "=" * 60,
        "Competition metric: classification rate = (# correct predictions) / (# rows).",
        "Same as accuracy; best possible is 1.0. Test-set rate is only visible on the leaderboard.",
        "Below: OOF classification rate on training data (proxy for generalization).",
        "",
        f"OOF classification rate: {oof_classification_rate:.6f}",
        "",
        "Per-class report (OOF):",
        report,
        "",
        "Confusion matrix rows=true, columns=predicted:",
        cm_df.to_string(),
        "",
        f"Submission: {submission_path.name}",
    ]
    summary_text = "\n".join(summary_lines)

    (output_dir / "summary.txt").write_text(summary_text, encoding="utf-8")
    (output_dir / "classification_report_oof.txt").write_text(report, encoding="utf-8")
    cm_df.to_csv(output_dir / "confusion_matrix_oof.csv", encoding="utf-8")
    oof_df.to_csv(output_dir / "oof_predictions.csv", index=False)
    test_counts.to_csv(output_dir / "test_prediction_counts.csv", index=False)

    print()
    print(summary_text)
