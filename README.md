<div align="center">

# PhishGuard AI
### Phishing website detection — applied machine learning + a tested Python service

[![CI](https://github.com/Purnima82/Phishing-Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Purnima82/Phishing-Detection/actions)
![Python](https://img.shields.io/badge/Python-3.11+-3776ab?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-scikit--learn-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/tests-60%20passing-brightgreen)

**[Live demo](#)** · [Results](reports/RESULTS.md) · [Error analysis](reports/error_analysis_full.md) · [Model card](docs/MODEL_CARD.md) · [Architecture](docs/ARCHITECTURE.md)

</div>

> **TODO before publishing:** replace `#` in *Live demo* with your Render URL, and add a screenshot/GIF of the scanner to `docs/`.

## Overview

PhishGuard AI classifies a URL as **Legitimate / Suspicious / Phishing** from 30 URL, domain and page features (UCI Phishing Websites dataset, 11,055 rows). It ships as a FastAPI service with a web UI, a Streamlit dashboard and a Chrome extension. Final-year B.Tech capstone, BBDU Lucknow (v1); this is the v3 rebuild focused on **evaluation honesty, engineering quality and explainability**.

## What v3 adds

| Area | v1 | v3 |
|---|---|---|
| Data | used as-is | validation, duplicate audit (**47% duplicate rows found and removed**), label-conflict analysis |
| Models | Random Forest (+ 3 others, single split) | Logistic Regression vs Random Forest vs XGBoost, stratified 5-fold CV, selection by **PR-AUC** on training data only |
| Metrics | accuracy-led | precision, recall, F1, PR-AUC, ROC-AUC, confusion matrix, threshold analysis, abstain ("Suspicious") band |
| Honesty | 97.51% headline | original number reproduced **and** re-measured without leakage; train/serve feature skew found and fixed |
| Explainability | impurity importance | SHAP global importance + per-request top-5 contributions in the API |
| Error analysis | none | per-segment FPR/FNR, over-represented feature values, confident mistakes, 5-seed stability, learning curve |
| Service | keep-alive crashed on startup (missing imports), open `DELETE /history`, no input checks | input validation, **SSRF protection**, timeouts, structured errors, logging, admin token, config via env |
| Quality | no tests | 60 pytest tests + GitHub Actions CI + ruff |

## Results

Hold-out set = 20% stratified split of the **de-duplicated** data (1,170 URLs). Model chosen by 5-fold CV on the training split only.

| Variant | Features | Model | Accuracy | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|---|---|
| `full` (benchmark) | 30 | XGBoost | **95.56%** | 96.46% | 94.87% | 95.66% | 99.43% |
| `live` (deployable) | 16 | XGBoost | **89.66%** | 92.15% | 87.42% | 89.72% | 96.51% |

5-fold CV F1: `full` 95.43 ± 0.50 · `live` 90.56 ± 0.70. Across five different splits: `full` 95.11 ± 0.89% accuracy, `live` 90.07 ± 0.32%.

### Two findings that change how to read the old 97.51%

1. **Duplicate leakage.** 5,206 of 11,055 rows (47%) are exact duplicates. The original protocol reproduces at **97.56%** with current library versions (97.51% in the original run), but 1,428 of its 2,211 test rows have an identical copy in the training set. On de-duplicated data the same type of model scores ~95%. Neither number is "wrong" — the second is the one that predicts performance on new URLs.
2. **Train/serve skew.** 14 of the 30 features cannot be computed from a URL alone (page-content checks, traffic/rank APIs) and the live extractor returns constants for them — including `URL_of_Anchor`, the model's #1 SHAP feature. The `live` variant is trained only on the 16 features the scanner truly computes, so its **89.7%** is the honest estimate of what the deployed scanner can do. `tests/test_features.py` fails if this list drifts.

Details, per-segment error rates and plots: [`reports/RESULTS.md`](reports/RESULTS.md), [`reports/error_analysis_live.md`](reports/error_analysis_live.md), SHAP in `reports/figures/`.

## Architecture

```mermaid
flowchart LR
  U[User / Chrome extension / Streamlit] -->|POST /scan| A[FastAPI]
  A --> V[url_utils: validate + SSRF guard]
  V --> F[feature_engineering: 30 features, 16 truly live]
  F --> M[(XGBoost pipeline .joblib)]
  M --> R[risk score + SHAP top-5]
  R --> D[(SQLite history)]
  R --> U
  subgraph offline
    T[ml.train] --> M
    E[ml.error_analysis / ml.explain] --> RP[reports/]
  end
```

More in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Quick start

```bash
git clone https://github.com/Purnima82/Phishing-Detection.git && cd Phishing-Detection
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

make train      # CV comparison, hold-out evaluation, writes models/ and reports/
make analyse    # error analysis  -> reports/error_analysis_*.md
make explain    # SHAP            -> reports/figures/shap_*.png
make test       # 60 tests
make run        # API at http://localhost:8000  (docs at /docs)
```

```bash
curl -X POST localhost:8000/scan -H "Content-Type: application/json" -d '{"url":"https://example.com"}'
```

The response contains `verdict`, `risk_score`, `ml_probability`, the 30 features, the model used, top-5 SHAP `explanations` and any `warnings`.

Configuration is environment-driven (see [`config.py`](config.py)): `PHISHGUARD_VARIANT`, `PHISHGUARD_ADMIN_TOKEN`, `PHISHGUARD_CORS`, thresholds, timeouts.

## Project structure

```
api.py  predictor.py  url_utils.py  config.py  logging_config.py  database.py
feature_engineering.py      live feature extraction (30 columns)
ml/    data.py  schema.py  train.py  error_analysis.py  explain.py
tests/ data, features, URL safety, pipeline, API
models/ reports/ docs/      artifacts, generated results, documentation
app.py index.html           Streamlit dashboard and web UI
.github/workflows/ci.yml    lint + tests on every push
```

## Limitations (read before trusting a verdict)

- The dataset is a 2014-era snapshot with no URL strings or timestamps: no temporal validation, and real phishing has drifted since. Expect lower accuracy on today's URLs.
- `live` accuracy (≈90%) is far from production-grade; this is a decision-support demo, not a replacement for blocklists such as Google Safe Browsing.
- The rule-based "risk boost" in `feature_engineering.extra_security_checks` is a heuristic that has **not** been validated on labelled URLs (the dataset has none).
- Adversarial robustness (attackers crafting URLs to evade the model) is untested.

Full discussion: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

## Chrome extension

Load `chrome-extension/` via `chrome://extensions` → Developer mode → *Load unpacked*. Point it at your deployed API URL. Restrict `PHISHGUARD_CORS` to your extension origin in production.

## Team

| Name | Enrollment No. |
|---|---|
| Aditya Kumar Singh | 1220432045 |
| Srishty Rai | 1220432545 |
| Poornima Singh | 1220432381 |

**Supervisor:** Mr. Ahmad Raza, Dept. of CSE, BBDU Lucknow

## References

1. UCI Machine Learning Repository — [Phishing Websites Dataset](https://archive.ics.uci.edu/dataset/327/phishing+websites) (Mohammad et al., 2014)
2. PhishTank — https://www.phishtank.com
3. Mohammad R., Thabtah F., McCluskey L. — *Neural Computing and Applications*, 2014
4. Verma R., Das A. — *What's in a URL: Fast feature extraction and malicious URL detection*, 2017
5. Lundberg & Lee — *A Unified Approach to Interpreting Model Predictions* (SHAP), 2017

## License

MIT — see [LICENSE](LICENSE).
