# Model card - PhishGuard AI

## Intended use
Decision support for flagging potentially malicious URLs in a demo web UI, dashboard and browser extension. **Not** intended as the sole control protecting users, and not evaluated for automated blocking.

## Data
UCI *Phishing Websites* dataset (Mohammad et al.): 11,055 rows, 30 features coded -1/0/1, labels phishing (-1) / legitimate (1). After removing 5,206 exact duplicates: 5,849 rows (3,019 phishing, 2,830 legitimate). 128 rows share an identical feature vector with a row of the opposite label (label noise / missing information) -> any model on these features has >= 1.09% unavoidable error. The dataset contains no raw URLs, dates or source information.

## Models
Logistic Regression, Random Forest, XGBoost compared with stratified 5-fold CV; XGBoost selected for both variants (`reports/RESULTS.md`).
- `full`: 30 features (benchmark).
- `live`: 16 features the real-time scanner can compute (default in production).

## Performance (de-duplicated hold-out, 1,170 URLs)
| Variant | Accuracy | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|
| full | 95.38% | 96.30% | 94.70% | 95.49% | 99.44% |
| live | 89.32% | 91.94% | 86.92% | 89.36% | 96.51% |

Stability over five splits: full 95.20 ± 1.02%, live 90.02 ± 0.43% accuracy

## Known weaknesses
- **Over-reliance on SSL state.** In the `live` model, phishing pages that present a valid certificate (SSL-coded legitimate) are missed ~67% of the time, while legitimate sites with no/odd SSL are often flagged. HTTPS no longer implies trustworthiness, so this is a real-world risk. See `reports/error_analysis_live.md`.
- **Train/serve skew.** 14 features are constants at inference; only the `live` variant accounts for this. Remaining live features (e.g. SSL state, domain age) are approximations of how the dataset authors defined them, so some skew remains.
- **Age of data / drift.** 2014-era snapshot; no temporal validation possible.
- **Unvalidated rule boost.** Keyword/TLD heuristics add up to +0.40 to the risk score without labelled evidence; it can be disabled with `PHISHGUARD_RULE_BOOST=false`.
- **No adversarial testing.** Attackers who know the features can evade them (e.g. buying a valid certificate, aging a domain).

## Ethical considerations
False positives block legitimate businesses and erode trust; false negatives expose users. The "Suspicious" band exists so uncertain cases are surfaced rather than forced. URL history is stored locally in SQLite; the clear-history endpoint requires an admin token.

## Maintenance
Re-run `make train analyse explain` after any data or feature change. Tests guard the stubbed-feature list and the absence of train/test duplicates. Artifacts record library versions and training time.
