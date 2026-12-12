"""Error analysis: *where* and *why* does the model fail?

    python -m ml.error_analysis            # writes reports/error_analysis_<variant>.md

Uses out-of-fold predictions over the whole de-duplicated dataset (every row is predicted by
a model that never saw it), which gives ~5x more errors to study than a single hold-out set.
Sections: overall errors, per-segment performance, feature values over-represented among
false positives / false negatives, confident mistakes, irreducible error, stability.
"""
from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from config import get_settings
from logging_config import get_logger, setup_logging
from ml import data as data_mod
from ml.schema import FEATURE_COLUMNS, LABEL

log = get_logger(__name__)

# Segments to slice on. Values are the dataset's own encoding (+1 legitimate-coded,
# 0 suspicious-coded, -1 phishing-coded); the dataset has no raw URL strings to re-derive them.
_CODE = {1: "coded legitimate (+1)", 0: "coded suspicious (0)", -1: "coded phishing (-1)"}
SEGMENTS = {
    f: _CODE for f in ("SSLfinal_State", "URL_Length", "having_Sub_Domain", "Prefix_Suffix",
                       "Shortining_Service", "having_IP_Address")
}


def _pc(x: float) -> str:
    return "n/a" if x != x else f"{x*100:.1f}%"


def _rates(y, pred) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    neg, pos = int((y == 0).sum()), int((y == 1).sum())
    return {"n": len(y), "accuracy": float((pred == y).mean()),
            "fpr": fp / neg if neg else float("nan"), "fnr": fn / pos if pos else float("nan")}


def oof_predictions(artifact: dict, df: pd.DataFrame, seed: int) -> np.ndarray:
    cols = artifact["features"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return cross_val_predict(clone(artifact["pipeline"]), df[cols], df[LABEL], cv=cv,
                             method="predict_proba")[:, 1]


def over_represented(df: pd.DataFrame, mask: np.ndarray, cols: list[str], min_support=30, min_errors=5, top=8):
    """Feature values whose error rate is far above the dataset-wide error rate (lift)."""
    base = mask.mean()
    rows = []
    for c in cols:
        for v, idx in df.groupby(c).groups.items():
            n = len(idx)
            k = int(mask[df.index.get_indexer(idx)].sum())
            if n >= min_support and k >= min_errors:
                rows.append({"feature": c, "value": int(v), "support": n, "errors": k,
                             "error_rate": k / n, "lift": (k / n) / base})
    return pd.DataFrame(rows).sort_values("lift", ascending=False).head(top)


def stability(df: pd.DataFrame, artifact: dict, seeds=range(5)) -> pd.DataFrame:
    cols = artifact["features"]
    out = []
    for sd in seeds:
        X_tr, X_te, y_tr, y_te = train_test_split(df[cols], df[LABEL], test_size=0.2, random_state=sd, stratify=df[LABEL])
        m = clone(artifact["pipeline"]).fit(X_tr, y_tr)
        p = m.predict(X_te)
        out.append({"seed": sd, "accuracy": (p == y_te).mean(), "precision": precision_score(y_te, p),
                    "recall": recall_score(y_te, p), "f1": f1_score(y_te, p)})
    return pd.DataFrame(out)


def learning_curve(df: pd.DataFrame, artifact: dict, seed: int, fracs=(0.1, 0.25, 0.5, 0.75, 1.0)) -> pd.DataFrame:
    cols = artifact["features"]
    X_tr, X_te, y_tr, y_te = train_test_split(df[cols], df[LABEL], test_size=0.2, random_state=seed, stratify=df[LABEL])
    rows = []
    for f in fracs:
        n = int(len(X_tr) * f)
        m = clone(artifact["pipeline"]).fit(X_tr.iloc[:n], y_tr.iloc[:n])
        rows.append({"train_fraction": f, "train_rows": n, "test_f1": f1_score(y_te, m.predict(X_te))})
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame, floatfmt=3) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for i in range(len(df)):
        cells = []
        for c in cols:
            v = df[c].iloc[i]
            cells.append(f"{v:.{floatfmt}f}" if pd.api.types.is_float_dtype(df[c]) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def analyse(variant: str) -> str:
    s = get_settings()
    art = joblib.load(s.model_dir / f"phishguard_{variant}.joblib")
    raw = data_mod.load_raw(s.data_path)
    df, rep = data_mod.clean(raw)
    cols = art["features"]
    proba = oof_predictions(art, df, s.random_state)
    pred = (proba >= 0.5).astype(int)
    y = df[LABEL].to_numpy()
    fp_mask, fn_mask = (pred == 1) & (y == 0), (pred == 0) & (y == 1)
    overall = _rates(y, pred)

    L = [f"# Error analysis - `{variant}` variant ({art['model_name']})\n",
         f"Out-of-fold predictions on {len(df):,} de-duplicated URLs (5-fold, every row scored by a model that "
         f"never saw it).\n",
         "## 1. Overall\n",
         f"- Accuracy **{overall['accuracy']*100:.2f}%**, false positives **{fp_mask.sum()}** "
         f"(FPR {overall['fpr']*100:.2f}% - legitimate sites flagged), false negatives **{fn_mask.sum()}** "
         f"(FNR {overall['fnr']*100:.2f}% - phishing missed).",
         f"- Irreducible floor: {rep['conflicting_label_rows']} rows share their exact feature vector with a row of the "
         f"opposite label, so *no* model on these features can beat **{rep['irreducible_error_floor_pct']}%** error.\n",
         "## 2. Does performance differ across URL categories?\n"]
    seg_rows = []
    for feat, names in SEGMENTS.items():
        if feat not in cols:
            continue
        for v, label in names.items():
            m = (df[feat] == v).to_numpy()
            if m.sum() >= 30:
                r = _rates(y[m], pred[m])
                seg_rows.append({"feature": feat, "segment": label, "n": r["n"],
                                 "phishing_share": f"{y[m].mean()*100:.0f}%",
                                 "accuracy": f"{r['accuracy']*100:.1f}%",
                                 "FPR": _pc(r["fpr"]), "FNR": _pc(r["fnr"])})
    L += [md_table(pd.DataFrame(seg_rows)), ""]

    L += ["## 3. Which feature values drive false positives / false negatives?\n",
          "`lift` = error rate within that feature value / dataset-wide rate of that error type.\n",
          f"**False positives** ({fp_mask.sum()} legitimate URLs flagged as phishing)\n",
          md_table(over_represented(df, fp_mask, cols)), "",
          f"**False negatives** ({fn_mask.sum()} phishing URLs missed)\n",
          md_table(over_represented(df, fn_mask, cols)), ""]

    conf = (fp_mask & (proba > 0.9)) | (fn_mask & (proba < 0.1))
    L += ["## 4. Confident mistakes\n",
          f"{int(conf.sum())} errors had probability >0.9 (FP) or <0.1 (FN) - the model was sure and wrong. "
          "These are the first rows to inspect for label noise or a missing feature; the rows are saved to "
          f"`error_analysis_{variant}_confident_errors.csv`.\n"]
    out = df.loc[conf, cols + [LABEL]].copy()
    out["predicted_probability"] = proba[conf].round(4)
    s.report_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(s.report_dir / f"error_analysis_{variant}_confident_errors.csv", index=False)

    st = stability(df, art)
    L += ["## 5. Is performance stable on unseen data?\n",
          "Five different stratified 80/20 splits (seeds 0-4):\n", md_table(st),
          f"\nMean accuracy **{st.accuracy.mean()*100:.2f}% ± {st.accuracy.std()*100:.2f}%**, "
          f"mean F1 **{st.f1.mean()*100:.2f}% ± {st.f1.std()*100:.2f}%**.\n",
          "Learning curve (does more data still help?):\n", md_table(learning_curve(df, art, s.random_state)), ""]

    # duplicate-leakage effect, measured rather than asserted
    X_raw = raw[FEATURE_COLUMNS][cols]
    y_raw = (raw["Result"] == -1).astype(int)
    Xa, Xb, ya, yb = train_test_split(X_raw, y_raw, test_size=0.2, random_state=s.random_state, stratify=y_raw)
    leaky = clone(art["pipeline"]).fit(Xa, ya)
    acc_leaky = (leaky.predict(Xb) == yb).mean()
    L += ["## 6. Effect of duplicate rows (data leakage)\n",
          f"Same model, same split seed, but duplicates kept: **{acc_leaky*100:.2f}%** accuracy vs "
          f"**{overall['accuracy']*100:.2f}%** out-of-fold on de-duplicated data. The difference is leakage, not skill.\n",
          "## 7. Limits of this analysis\n",
          "- The dataset has no URL strings or timestamps, so URL-category slices use the encoded features and there is "
          "no temporal (train-on-old, test-on-new) evaluation. Phishing tactics drift, so real-world accuracy will "
          "likely be lower than any number here.",
          "- Features were extracted by the dataset authors in 2014-era conditions; see `docs/MODEL_CARD.md`."]
    text = "\n".join(L)
    (s.report_dir / f"error_analysis_{variant}.md").write_text(text, encoding="utf-8")
    return text


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["full", "live"])
    args = ap.parse_args(argv)
    setup_logging(get_settings().log_level)
    for v in args.variants:
        analyse(v)
        log.info("wrote error_analysis_%s.md", v)


if __name__ == "__main__":
    main()
