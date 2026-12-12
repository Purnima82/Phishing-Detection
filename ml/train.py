"""Train, compare and persist the phishing classifiers.

    python -m ml.train                  # both variants, 5-fold CV, writes models/ + reports/
    python -m ml.train --fast           # tiny/quick run (used by the tests)
    python -m ml.train --write-legacy   # also refresh the files the Streamlit app.py reads

Protocol
--------
1. Load -> validate -> drop exact duplicate rows (see ml/data.py).
2. Stratified 80/20 hold-out split. The test set is never used for model selection.
3. Compare Logistic Regression, Random Forest and XGBoost with stratified 5-fold CV on the
   training part only; pick the winner by mean PR-AUC (ties broken by F1).
4. Refit the winner on the full training split, report hold-out metrics, a confusion matrix,
   a threshold analysis and the "Suspicious band" coverage.
5. Save a single versioned artifact (pipeline + feature list + metrics) per variant.

Two feature variants are trained: `full` (all 30 columns, the benchmark) and `live`
(only the 17 columns the real-time scanner can compute, see ml/schema.py).
"""
from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import FunctionTransformer, StandardScaler  # noqa: E402

from config import get_settings  # noqa: E402
from logging_config import get_logger, setup_logging  # noqa: E402
from ml import data as data_mod  # noqa: E402
from ml.schema import FEATURE_COLUMNS, VARIANTS, columns_for  # noqa: E402

try:
    from xgboost import XGBClassifier
except ImportError:  # keep the project usable without xgboost
    XGBClassifier = None

log = get_logger(__name__)


# ── model zoo ────────────────────────────────────────────────────────────────
def model_zoo(seed: int, fast: bool = False) -> dict:
    n = 40 if fast else 300
    zoo = {
        "Logistic Regression": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=seed)),
        ]),
        "Random Forest": RandomForestClassifier(n_estimators=n, n_jobs=-1, random_state=seed),
    }
    if XGBClassifier is not None:
        zoo["XGBoost"] = XGBClassifier(
            n_estimators=n, max_depth=4, learning_rate=0.1, subsample=0.9, colsample_bytree=0.9,
            eval_metric="logloss", random_state=seed, n_jobs=-1,
        )
    else:
        log.warning("xgboost not installed - skipping XGBoost")
    return zoo


# ── metrics ──────────────────────────────────────────────────────────────────
def holdout_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "false_positive_rate": fp / (fp + tn),
        "false_negative_rate": fn / (fn + tp),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def threshold_table(y_true, proba, thresholds=(0.3, 0.4, 0.5, 0.6, 0.7)) -> list[dict]:
    rows = []
    for t in thresholds:
        pred = (proba >= t).astype(int)
        rows.append({
            "threshold": t,
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred),
            "f1": f1_score(y_true, pred),
        })
    return rows


def suspicious_band(y_true, proba, low: float, high: float) -> dict:
    """What happens if we abstain ('Suspicious') when the model is unsure?"""
    y_true = np.asarray(y_true)
    confident = (proba <= low) | (proba >= high)
    pred = (proba >= high).astype(int)
    return {
        "band": [low, high],
        "coverage": float(confident.mean()),
        "accuracy_on_confident": float(accuracy_score(y_true[confident], pred[confident])),
        "accuracy_if_forced": float(accuracy_score(y_true, (proba >= 0.5).astype(int))),
    }


# ── core training routine for one variant ────────────────────────────────────
def train_variant(df: pd.DataFrame, data_report: dict, variant: str, *, fast: bool = False,
                  model_dir=None, report_dir=None, seed: int | None = None) -> dict:
    s = get_settings()
    seed = s.random_state if seed is None else seed
    model_dir = model_dir or s.model_dir
    report_dir = report_dir or s.report_dir
    cols = columns_for(variant)
    X_tr, X_te, y_tr, y_te = data_mod.make_split(df, cols, s.test_size, seed)
    folds = 3 if fast else s.cv_folds
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
               "f1": "f1", "roc_auc": "roc_auc", "pr_auc": "average_precision"}

    results, fitted = {}, {}
    for name, est in model_zoo(seed, fast).items():
        log.info("[%s] cross-validating %s", variant, name)
        cvr = cross_validate(clone(est), X_tr, y_tr, cv=cv, scoring=scoring, n_jobs=1)
        cv_summary = {m: {"mean": float(cvr[f"test_{m}"].mean()), "std": float(cvr[f"test_{m}"].std())}
                      for m in scoring}
        model = clone(est).fit(X_tr, y_tr)
        proba = model.predict_proba(X_te)[:, 1]
        results[name] = {"cv": cv_summary, "test": holdout_metrics(y_te, proba)}
        fitted[name] = (model, proba)

    # model selection uses CV only - never the test set
    best = max(results, key=lambda n: (results[n]["cv"]["pr_auc"]["mean"], results[n]["cv"]["f1"]["mean"]))
    best_model, best_proba = fitted[best]
    log.info("[%s] selected %s", variant, best)

    metrics = {
        "variant": variant,
        "n_features": len(cols),
        "best_model": best,
        "selection_rule": "highest mean CV PR-AUC on the training split (ties: CV F1)",
        "split": {"train": len(X_tr), "test": len(X_te), "seed": seed, "cv_folds": folds},
        "models": results,
        "best_test": results[best]["test"],
        "threshold_analysis": threshold_table(y_te, best_proba),
        "suspicious_band": suspicious_band(y_te, best_proba, s.safe_threshold, s.phishing_threshold),
    }

    artifact = {
        "pipeline": best_model,
        "features": cols,
        "variant": variant,
        "model_name": best,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
        "metrics": metrics,
        "data_report": data_report,
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_dir / f"phishguard_{variant}.joblib", compress=3)
    _plots(variant, y_te, {n: p for n, (_, p) in fitted.items()}, metrics, report_dir)
    return {"metrics": metrics, "artifact": artifact, "X_test": X_te, "y_test": y_te}


# ── reproduce the original (v1) number honestly ──────────────────────────────
def reproduce_legacy_protocol(raw: pd.DataFrame, seed: int = 42) -> dict:
    """Re-run the ORIGINAL protocol: duplicates kept, StandardScaler, RF(100), 80/20 split.

    This is the setup behind the original 97.51% figure. It is kept so the old number can
    be verified, and so the effect of de-duplication is visible next to it.
    """
    X = raw[FEATURE_COLUMNS]
    y = (raw["Result"] == -1).astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    sc = StandardScaler().fit(X_tr)
    rf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1).fit(sc.transform(X_tr), y_tr)
    proba = rf.predict_proba(sc.transform(X_te))[:, 1]
    m = holdout_metrics(y_te, proba)
    m["rows"] = len(raw)
    train_rows = set(map(tuple, X_tr.to_numpy()))
    m["test_rows_also_in_train"] = int(sum(tuple(r) in train_rows for r in X_te.to_numpy()))
    return m


# ── plots ────────────────────────────────────────────────────────────────────
def _plots(variant, y_te, probas: dict, metrics: dict, report_dir) -> None:
    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    best = metrics["best_model"]
    cm = np.array(metrics["best_test"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=13,
                color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Legit", "Phishing"])
    ax.set_yticks([0, 1], ["Legit", "Phishing"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{best} - confusion matrix ({variant})")
    fig.tight_layout()
    fig.savefig(fig_dir / f"{variant}_confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4))
    for name, p in probas.items():
        pr, rc, _ = precision_recall_curve(y_te, p)
        ax.plot(rc, pr, label=f"{name} (AP={average_precision_score(y_te, p):.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-recall curves ({variant})")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / f"{variant}_pr_curves.png", dpi=150)
    plt.close(fig)

    names = list(metrics["models"])
    means = [metrics["models"][n]["cv"]["f1"]["mean"] * 100 for n in names]
    stds = [metrics["models"][n]["cv"]["f1"]["std"] * 100 for n in names]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.bar(names, means, yerr=stds, capsize=4, color="#3b82c4")
    ax.set_ylim(min(means) - 5, 100)
    ax.set_ylabel("CV F1 (%)")
    ax.set_title(f"Model comparison - 5-fold CV ({variant})")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout()
    fig.savefig(fig_dir / f"{variant}_model_comparison.png", dpi=150)
    plt.close(fig)


# ── reporting ────────────────────────────────────────────────────────────────
def _pct(x: float) -> str:
    return f"{x * 100:.2f}"


def write_results_md(all_metrics: dict, data_report: dict, legacy: dict, report_dir) -> None:
    L = ["# Results (auto-generated by `python -m ml.train`)\n",
         "## Data\n",
         f"- Raw rows: **{data_report['rows_raw']:,}** -> exact duplicates removed: "
         f"**{data_report['duplicate_rows_removed']:,}** ({data_report['duplicate_share_pct']}%) -> "
         f"clean rows: **{data_report['rows_clean']:,}**",
         f"- Class balance (clean): {data_report['phishing']:,} phishing / {data_report['legitimate']:,} legitimate",
         f"- Missing values: {data_report['missing_values']}",
         f"- Rows whose features are identical to another row with the *opposite* label: "
         f"{data_report['conflicting_label_rows']} -> irreducible error floor >= "
         f"{data_report['irreducible_error_floor_pct']}% for this feature set\n",
         "## Reproducing the original 97.51%\n",
         "Original protocol (duplicates kept, scaled, Random Forest 100 trees, 80/20 split, seed 42):\n",
         f"- Accuracy **{_pct(legacy['accuracy'])}%**, precision {_pct(legacy['precision'])}%, "
         f"recall {_pct(legacy['recall'])}%, F1 {_pct(legacy['f1'])}%, ROC-AUC {_pct(legacy['roc_auc'])}%",
         f"- {legacy['test_rows_also_in_train']:,} of the {sum(map(sum, legacy['confusion_matrix'])):,} "
         "test rows have an exact copy in the training set (leakage).\n"]
    for variant, m in all_metrics.items():
        L += [f"## Variant `{variant}` ({m['n_features']} features) - selected model: **{m['best_model']}**\n",
              f"Split: {m['split']['train']:,} train / {m['split']['test']:,} test, "
              f"{m['split']['cv_folds']}-fold stratified CV on the training split. "
              f"Selection rule: {m['selection_rule']}.\n",
              "| Model | CV F1 (mean ± std) | CV PR-AUC | Test acc | Test precision | Test recall | Test F1 | Test PR-AUC |",
              "|---|---|---|---|---|---|---|---|"]
        for name, r in m["models"].items():
            t, c = r["test"], r["cv"]
            L.append(f"| {name} | {_pct(c['f1']['mean'])} ± {_pct(c['f1']['std'])} | {_pct(c['pr_auc']['mean'])} | "
                     f"{_pct(t['accuracy'])} | {_pct(t['precision'])} | {_pct(t['recall'])} | "
                     f"{_pct(t['f1'])} | {_pct(t['pr_auc'])} |")
        b, sb = m["best_test"], m["suspicious_band"]
        tn, fp, fn, tp = (v for row in b["confusion_matrix"] for v in row)
        L += ["", f"**Confusion matrix ({m['best_model']}, hold-out):** TN={tn}, FP={fp}, FN={fn}, TP={tp} "
                  f"(FPR {_pct(b['false_positive_rate'])}%, FNR {_pct(b['false_negative_rate'])}%)\n",
              f"**Abstain band** ({sb['band'][0]}-{sb['band'][1]} = 'Suspicious'): the model commits on "
              f"{_pct(sb['coverage'])}% of URLs with {_pct(sb['accuracy_on_confident'])}% accuracy there "
              f"(forced decisions on everything: {_pct(sb['accuracy_if_forced'])}%).\n",
              "| Threshold | Precision | Recall | F1 |", "|---|---|---|---|"]
        L += [f"| {t['threshold']} | {_pct(t['precision'])} | {_pct(t['recall'])} | {_pct(t['f1'])} |"
              for t in m["threshold_analysis"]]
        L.append(f"\n![PR curves](figures/{variant}_pr_curves.png) ![Confusion matrix](figures/{variant}_confusion_matrix.png)\n")
    (report_dir / "RESULTS.md").write_text("\n".join(L), encoding="utf-8")


def write_legacy_files(artifact: dict, y_test, X_test, all_metrics: dict, data_report: dict) -> None:
    """Refresh the files the original Streamlit app.py loads (pickles + eval_results.json)."""
    import pickle
    s = get_settings()
    base = s.data_path.parent
    model = artifact["pipeline"]
    m = artifact["metrics"]
    proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    idx = np.linspace(0, len(fpr) - 1, 25, dtype=int)
    clf = model.named_steps["clf"] if hasattr(model, "named_steps") else model
    imp = getattr(clf, "feature_importances_", None)
    top = []
    if imp is not None:
        top = sorted(zip(artifact["features"], [round(float(v), 2) for v in imp * 100], strict=True), key=lambda x: -x[1])[:12]
    t = m["best_test"]
    legacy = {
        "model_type": type(clf).__name__,
        "dataset": {"total": data_report["rows_clean"], "phishing": data_report["phishing"],
                    "legitimate": data_report["legitimate"]},
        "n_features": m["n_features"],
        "rf_test_metrics": {  # key name kept for app.py compatibility; holds the selected model
            "accuracy": round(t["accuracy"] * 100, 2), "precision": round(t["precision"] * 100, 2),
            "recall": round(t["recall"] * 100, 2), "f1_score": round(t["f1"] * 100, 2),
            "roc_auc": round(t["roc_auc"] * 100, 2)},
        "cv_metrics": {"acc_mean": round(m["models"][m["best_model"]]["cv"]["accuracy"]["mean"] * 100, 2),
                       "acc_std": round(m["models"][m["best_model"]]["cv"]["accuracy"]["std"] * 100, 2),
                       "f1_mean": round(m["models"][m["best_model"]]["cv"]["f1"]["mean"] * 100, 2),
                       "roc_mean": round(m["models"][m["best_model"]]["cv"]["roc_auc"]["mean"] * 100, 2)},
        "confusion_matrix": t["confusion_matrix"],
        "top_features": [[k, v] for k, v in top],
        "roc_curve": {"fpr": fpr[idx].tolist(), "tpr": tpr[idx].tolist()},
        "model_comparison": {n: {"accuracy": round(r["test"]["accuracy"] * 100, 2),
                                 "precision": round(r["test"]["precision"] * 100, 2),
                                 "recall": round(r["test"]["recall"] * 100, 2),
                                 "f1": round(r["test"]["f1"] * 100, 2),
                                 "auc": round(r["test"]["roc_auc"] * 100, 2)} for n, r in m["models"].items()},
        "cv_fold_accs": [],
        "best_model": m["best_model"],
    }
    (base / "eval_results.json").write_text(json.dumps(legacy, indent=2), encoding="utf-8")
    with open(base / "phishing_model_rf.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(base / "scaler_rf.pkl", "wb") as f:
        pickle.dump(FunctionTransformer(), f)  # identity: scaling now lives inside the pipeline
    log.info("Legacy files refreshed for app.py")


# ── CLI ──────────────────────────────────────────────────────────────────────
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--fast", action="store_true", help="small models, 3-fold CV (smoke test)")
    ap.add_argument("--write-legacy", action="store_true", help="refresh pickles + eval_results.json for app.py")
    args = ap.parse_args(argv)

    s = get_settings()
    setup_logging(s.log_level)
    raw = data_mod.load_raw(s.data_path)
    df, data_report = data_mod.clean(raw)
    legacy = reproduce_legacy_protocol(raw, s.random_state)
    log.info("Original protocol reproduces accuracy=%.2f%%", legacy["accuracy"] * 100)

    s.report_dir.mkdir(parents=True, exist_ok=True)
    all_metrics, runs = {}, {}
    for v in args.variants:
        runs[v] = train_variant(df, data_report, v, fast=args.fast)
        all_metrics[v] = runs[v]["metrics"]

    payload = {"data": data_report, "legacy_protocol": legacy, "variants": all_metrics}
    (s.report_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_results_md(all_metrics, data_report, legacy, s.report_dir)

    if args.write_legacy and "full" in runs:
        r = runs["full"]
        write_legacy_files(r["artifact"], r["y_test"], r["X_test"], all_metrics, data_report)

    for v, m in all_metrics.items():
        b = m["best_test"]
        print(f"[{v}] {m['best_model']}: acc={b['accuracy']:.4f} f1={b['f1']:.4f} pr_auc={b['pr_auc']:.4f}")


if __name__ == "__main__":
    main()
