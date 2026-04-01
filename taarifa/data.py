"""Load and merge competition CSVs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_training_frames(data_dir: Path) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Load training values + labels.

    Returns
    -------
    X_train : features only (no id, no label)
    y_raw : status_group strings
    train_ids : id Series aligned with X_train / y_raw
    """
    train_values = pd.read_csv(data_dir / "TrainingSetValues.csv", low_memory=False)
    train_labels = pd.read_csv(data_dir / "TrainingSetLabels.csv", low_memory=False)
    train = train_values.merge(train_labels, on="id", how="inner")
    train_ids = train["id"]
    y_raw = train["status_group"]
    X_train = train.drop(columns=["id", "status_group"])
    return X_train, y_raw, train_ids


def load_test_frame(data_dir: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load test features and ids."""
    test_values = pd.read_csv(data_dir / "TestSetValues.csv", low_memory=False)
    test_ids = test_values["id"]
    X_test = test_values.drop(columns=["id"])
    return X_test, test_ids
