"""Loading, validating and cleaning the UCI Phishing Websites dataset."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from scipy.io import arff
from sklearn.model_selection import train_test_split

from logging_config import get_logger
from ml.schema import FEATURE_COLUMNS, LABEL, TARGET, VALID_VALUES

log = get_logger(__name__)


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the ARFF file into an all-integer DataFrame."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.DataFrame(arff.loadarff(path)[0])
    return df.apply(lambda col: col.map(lambda x: int(x.decode() if isinstance(x, bytes) else x)))


def validate_features(df: pd.DataFrame, columns: list[str] | None = None) -> None:
    """Raise ValueError if columns are missing, contain nulls or fall outside {-1, 0, 1}."""
    columns = columns or FEATURE_COLUMNS
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    if df[columns].isna().any().any():
        bad = df[columns].columns[df[columns].isna().any()].tolist()
        raise ValueError(f"Null values in columns: {bad}")
    for c in columns:
        extra = set(df[c].unique()) - VALID_VALUES
        if extra:
            raise ValueError(f"Column {c!r} has unexpected values {sorted(extra)}")


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Validate, drop exact duplicate rows and encode the label (phishing = 1).

    Returns the cleaned frame and a report describing what was removed. 47% of the raw
    UCI rows are exact duplicates; leaving them in lets the same sample land in both the
    train and test split, which inflates every reported metric.
    """
    validate_features(df)
    n_raw = len(df)
    n_missing = int(df.isna().sum().sum())
    n_dup = int(df.duplicated().sum())

    out = df.drop_duplicates().reset_index(drop=True)
    out[LABEL] = (out[TARGET] == -1).astype(int)
    out = out.drop(columns=[TARGET])

    # After removing exact duplicates, any repeated feature vector has conflicting labels.
    conflict_rows = int(out.duplicated(FEATURE_COLUMNS, keep=False).sum())
    grp = out.groupby(FEATURE_COLUMNS)[LABEL].agg(["sum", "count"])
    min_errors = int(((grp["sum"]).combine(grp["count"] - grp["sum"], min)).sum())

    report = {
        "rows_raw": n_raw,
        "missing_values": n_missing,
        "duplicate_rows_removed": n_dup,
        "duplicate_share_pct": round(100 * n_dup / n_raw, 2),
        "rows_clean": len(out),
        "phishing": int(out[LABEL].sum()),
        "legitimate": int((out[LABEL] == 0).sum()),
        "conflicting_label_rows": conflict_rows,
        "irreducible_error_floor_pct": round(100 * min_errors / len(out), 2),
    }
    log.info("Data cleaned: %s", report)
    return out, report


def make_split(df: pd.DataFrame, columns: list[str], test_size: float = 0.2, seed: int = 42):
    """Stratified train/test split. Every module uses this so splits are identical."""
    return train_test_split(
        df[columns], df[LABEL], test_size=test_size, random_state=seed, stratify=df[LABEL]
    )
