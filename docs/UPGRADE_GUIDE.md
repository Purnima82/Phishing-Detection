# Upgrade guide - from v1 capstone to v3

## 1. Add the files

Copy everything from this package into the root of your repo (keep your existing `app.py`, `index.html`, `feature_engineering.py` layout). Files that **replace** yours: `api.py`, `database.py`, `build.sh`, `render.yaml`, `requirements.txt`, `README.md`, `feature_engineering.py` (one-line `strict=True` change). Everything else is new.

`model_evaluation.py` is superseded by `ml/train.py`. Keep it for a release, then delete it.

## 2. Run it locally and verify the numbers yourself

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
make train analyse explain test                        # or run the python -m commands in the Makefile
```

Open `reports/RESULTS.md`. Your numbers may differ from the README by a few tenths (library versions, CPU). **Whatever your machine prints is what you put on your resume and README.** Update the README table if they differ.

## 3. Git hygiene (commit in logical steps - reviewers read history)

```bash
git checkout -b v3-upgrade
git rm --cached history.db && echo "history.db" >> .gitignore   # runtime data should not be in git
git add config.py logging_config.py ml/ && git commit -m "Add ML pipeline: validation, dedup, CV model comparison, PR-AUC selection"
git add url_utils.py predictor.py api.py database.py && git commit -m "Rewrite API: validation, SSRF guard, timeouts, logging, fix startup crash"
git add tests/ ruff.toml .github/ Makefile && git commit -m "Add 60 tests and CI"
git add reports/ models/ && git commit -m "Add generated reports, SHAP plots, model artifacts"
git add README.md docs/ requirements*.txt build.sh render.yaml && git commit -m "Docs: README, architecture, model card; pin build"
git push -u origin v3-upgrade     # open a Pull Request, let CI go green, merge
```

## 4. Deploy (Render)

Push, then in the Render dashboard set `PHISHGUARD_ADMIN_TOKEN` (any long random string) and `PHISHGUARD_KEEP_ALIVE_URL` (your `/health` URL). Put the live URL in the README. Restrict `PHISHGUARD_CORS` to your frontend and extension origins.

## 5. Optional: make the Streamlit app use the new service

In `app.py`, replace the block that loads the pickles and computes `ml_prob` / `final` with:

```python
from predictor import Predictor
predictor = st.cache_resource(Predictor)()      # once, at the top
result = predictor.scan(url)                    # inside the button handler
final, verdict, feats = result["risk_score"], result["verdict"], result["features"]
```

Or run `python -m ml.train --write-legacy` once to refresh the pickles and `eval_results.json` that the current `app.py` reads (it then shows the new, honest metrics without code changes).

## 6. Things I found in your repo that you should know about

- `api.py` (v1) used `asyncio` and `httpx` without importing them, which raises `NameError` at startup. Fixed; the keep-alive URL is now an env var instead of hard-coded.
- `build.sh` called `requirements_full.txt`, which doesn't exist; `requirements.txt` pinned scikit-learn twice.
- `history.db` and 10 MB of `.pkl` files were committed.
- `README` lists three team members; if your resume says you led a larger team, make the two agree before an interviewer compares them.
- The `chrome-extension/` folder the README refers to isn't in the repo. Add it or remove the section.
- `feature_engineering.py`: `Abnormal_URL` is always `1` (`netloc in url` is always true). Handled by marking it stubbed.

## 7. How to talk about it (30-second version)

> "I rebuilt my capstone as an applied-ML project. First I audited the data: 47% of the rows were exact duplicates, so my original 97.5% was inflated by train/test leakage. After de-duplicating and comparing logistic regression, random forest and XGBoost with stratified cross-validation, I get about 95.6% accuracy and 99.4% PR-AUC. I also found that 14 of the 30 features can't be computed from a URL in real time, so I trained a second model on the 16 that can - that one scores about 90%, which is the honest number for the deployed scanner. I added SHAP explanations, error analysis, a hardened FastAPI service and CI."

Likely questions, short answers:

| Question | Answer |
|---|---|
| Why PR-AUC, not accuracy? | Costs of false alarms and missed phishing differ; PR-AUC evaluates the precision/recall trade-off across thresholds and isn't dominated by the easy majority. |
| Why did accuracy drop from 97.5? | Duplicates leaked between train and test (1,428 of 2,211 test rows had a copy in train). The drop is the measurement getting honest, not the model getting worse. |
| What is train/serve skew? | The model was trained on features the dataset authors extracted from page content and APIs; the live scanner returns constants for 14 of them. So I trained a model on the 16 computable ones. |
| Where does the model fail? | Mostly on SSL: phishing pages with valid certificates are missed (~67% FNR in the live model), and legitimate sites without clean SSL are flagged. |
| How do you know it generalises? | 5-fold CV, five different splits (std < 1 point), learning curve. Limit: no temporal split because the data has no dates. |
| Why XGBoost? | Highest CV PR-AUC in both variants; selection used training data only. |
| Why SHAP over feature importances? | Impurity importance is biased and global-only; SHAP gives signed per-prediction contributions, which the API returns. |
| What security issue did you handle? | SSRF: the scanner connects to user-supplied hosts, so localhost, private IPs, metadata IPs and decimal/hex IP encodings are blocked; unit-tested. |
| What would you do next? | Train on raw URL/lexical features from a fresh labelled URL feed (no skew, temporal split), calibrate probabilities, add drift monitoring and Docker. |

## 8. Resume bullets (use only after step 2 confirms the numbers)

**PhishGuard AI - Phishing URL Detection** | Python, scikit-learn, XGBoost, SHAP, FastAPI, Streamlit | [GitHub] | [Live demo]
- Compared Logistic Regression, Random Forest and XGBoost with stratified 5-fold CV and PR-AUC selection; XGBoost reached 95.6% accuracy / 95.7% F1 on a de-duplicated hold-out set.
- Audited the dataset: found 47% duplicate rows causing train/test leakage and 14 of 30 features unavailable at inference; trained a 16-feature deployable model (89.7% accuracy) to report realistic performance.
- Performed error analysis (per-segment FPR/FNR, confident errors, 5-split stability) and SHAP explainability, exposing top feature contributions per prediction via the API.
- Hardened the FastAPI service with input validation, SSRF protection, timeouts, logging and token-protected admin routes; added 60 pytest tests and GitHub Actions CI.

## 9. Next-level ideas (in order of value)
1. Add a lexical-URL model (length, entropy, digits, token counts, TLD) trained on a fresh labelled URL list (e.g. PhishTank + a top-sites list) - removes the skew and allows a time-based split.
2. Probability calibration (`CalibratedClassifierCV`) and a reliability curve.
3. Log predictions and track drift (population stability index) on the SQLite history.
4. Dockerfile + `docker compose up` for one-command demo.
