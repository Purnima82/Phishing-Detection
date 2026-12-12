"""Global explainability with SHAP.

    python -m ml.explain        # writes reports/shap_<variant>_*.png and shap_<variant>_importance.csv

Compares SHAP importance with the model's built-in impurity importance: when the two disagree,
impurity importance is biased toward high-cardinality / noisy features and SHAP is the one to trust.
"""
from __future__ import annotations

import argparse

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

from config import get_settings  # noqa: E402
from logging_config import get_logger, setup_logging  # noqa: E402
from ml import data as data_mod  # noqa: E402

log = get_logger(__name__)


def positive_class_values(values) -> np.ndarray:
    """Normalise shap output across versions/models to shape (n_samples, n_features)."""
    if isinstance(values, list):
        return np.asarray(values[1])
    values = np.asarray(values)
    return values[..., 1] if values.ndim == 3 else values


def explain_variant(variant: str, max_rows: int = 1500) -> pd.DataFrame:
    s = get_settings()
    art = joblib.load(s.model_dir / f"phishguard_{variant}.joblib")
    df, _ = data_mod.clean(data_mod.load_raw(s.data_path))
    cols = art["features"]
    _, X_te, _, _ = data_mod.make_split(df, cols, s.test_size, s.random_state)
    X = X_te.sample(min(max_rows, len(X_te)), random_state=s.random_state)
    clf = art["pipeline"].named_steps["clf"] if hasattr(art["pipeline"], "named_steps") else art["pipeline"]
    sv = positive_class_values(shap.TreeExplainer(clf).shap_values(X))

    fig_dir = s.report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for kind, fname in (("bar", "bar"), ("dot", "beeswarm")):
        shap.summary_plot(sv, X, plot_type=kind, show=False, max_display=15)
        plt.title(f"SHAP feature importance ({variant}, {art['model_name']})")
        plt.tight_layout()
        plt.savefig(fig_dir / f"shap_{variant}_{fname}.png", dpi=150)
        plt.close()

    out = pd.DataFrame({"feature": cols, "mean_abs_shap": np.abs(sv).mean(0)})
    if hasattr(clf, "feature_importances_"):
        out["builtin_importance"] = clf.feature_importances_
        out["rank_shap"] = out.mean_abs_shap.rank(ascending=False).astype(int)
        out["rank_builtin"] = out.builtin_importance.rank(ascending=False).astype(int)
    out = out.sort_values("mean_abs_shap", ascending=False)
    out.to_csv(s.report_dir / f"shap_{variant}_importance.csv", index=False)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["full", "live"])
    args = ap.parse_args(argv)
    setup_logging(get_settings().log_level)
    for v in args.variants:
        top = explain_variant(v).head(5)
        log.info("[%s] top SHAP features: %s", v, ", ".join(top.feature))


if __name__ == "__main__":
    main()
