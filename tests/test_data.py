import pandas as pd
import pytest

from config import get_settings
from ml import data
from ml.schema import FEATURE_COLUMNS, LABEL, LIVE_FEATURES, STUBBED_FEATURES


@pytest.fixture(scope="module")
def raw():
    return data.load_raw(get_settings().data_path)


def test_raw_shape(raw):
    assert raw.shape == (11055, 31)


def test_clean_removes_duplicates_and_encodes_label(raw):
    df, rep = data.clean(raw)
    assert not df.duplicated().any()
    assert rep["rows_clean"] == len(df) == rep["rows_raw"] - rep["duplicate_rows_removed"]
    assert set(df[LABEL].unique()) == {0, 1}
    assert rep["phishing"] + rep["legitimate"] == len(df)


def test_no_train_test_leakage_after_cleaning(raw):
    df, _ = data.clean(raw)
    X_tr, X_te, _, _ = data.make_split(df, FEATURE_COLUMNS, 0.2, 42)
    train_rows = set(map(tuple, X_tr.to_numpy()))
    # the only feature-vector overlap allowed is the label-conflict rows (identical features, other label)
    overlap = sum(tuple(r) in train_rows for r in X_te.to_numpy())
    assert overlap <= df.duplicated(FEATURE_COLUMNS, keep=False).sum()


def test_split_is_deterministic_and_stratified(raw):
    df, _ = data.clean(raw)
    a = data.make_split(df, FEATURE_COLUMNS, 0.2, 42)
    b = data.make_split(df, FEATURE_COLUMNS, 0.2, 42)
    pd.testing.assert_frame_equal(a[1], b[1])
    assert abs(a[3].mean() - df[LABEL].mean()) < 0.01


def test_validation_rejects_bad_values(raw):
    bad = raw.copy()
    bad.loc[0, "Favicon"] = 5
    with pytest.raises(ValueError, match="unexpected values"):
        data.validate_features(bad)


def test_validation_rejects_missing_column(raw):
    with pytest.raises(ValueError, match="Missing feature columns"):
        data.validate_features(raw.drop(columns=["Favicon"]))


def test_validation_rejects_nulls(raw):
    bad = raw.astype(float).copy()
    bad.loc[0, "port"] = None
    with pytest.raises(ValueError, match="Null values"):
        data.validate_features(bad)


def test_schema_partition():
    assert len(FEATURE_COLUMNS) == 30
    assert len(STUBBED_FEATURES) == 14 and len(LIVE_FEATURES) == 16
    assert set(STUBBED_FEATURES).isdisjoint(LIVE_FEATURES)
