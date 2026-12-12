# Error analysis - `live` variant (XGBoost)

Out-of-fold predictions on 5,849 de-duplicated URLs (5-fold, every row scored by a model that never saw it).

## 1. Overall

- Accuracy **90.31%**, false positives **254** (FPR 8.98% - legitimate sites flagged), false negatives **313** (FNR 10.37% - phishing missed).
- Irreducible floor: 128 rows share their exact feature vector with a row of the opposite label, so *no* model on these features can beat **1.09%** error.

## 2. Does performance differ across URL categories?

| feature | segment | n | phishing_share | accuracy | FPR | FNR |
|---|---|---|---|---|---|---|
| SSLfinal_State | coded legitimate (+1) | 3000 | 15% | 88.1% | 2.4% | 67.1% |
| SSLfinal_State | coded suspicious (0) | 721 | 99% | 99.0% | 85.7% | 0.1% |
| SSLfinal_State | coded phishing (-1) | 2128 | 88% | 90.5% | 70.5% | 0.9% |
| URL_Length | coded legitimate (+1) | 1075 | 45% | 92.0% | 6.9% | 9.3% |
| URL_Length | coded suspicious (0) | 96 | 61% | 97.9% | 0.0% | 3.4% |
| URL_Length | coded phishing (-1) | 4678 | 53% | 89.8% | 9.7% | 10.7% |
| having_Sub_Domain | coded legitimate (+1) | 2088 | 26% | 91.3% | 5.2% | 18.4% |
| having_Sub_Domain | coded suspicious (0) | 2058 | 69% | 88.5% | 18.0% | 8.6% |
| having_Sub_Domain | coded phishing (-1) | 1703 | 61% | 91.3% | 9.1% | 8.5% |
| Prefix_Suffix | coded legitimate (+1) | 701 | 0% | 100.0% | 0.0% | n/a |
| Prefix_Suffix | coded phishing (-1) | 5148 | 59% | 89.0% | 11.9% | 10.4% |
| Shortining_Service | coded legitimate (+1) | 5031 | 53% | 89.8% | 10.0% | 10.5% |
| Shortining_Service | coded phishing (-1) | 818 | 42% | 93.6% | 4.0% | 9.6% |
| having_IP_Address | coded legitimate (+1) | 3313 | 47% | 89.6% | 8.3% | 12.9% |
| having_IP_Address | coded phishing (-1) | 2536 | 58% | 91.3% | 10.1% | 7.7% |

## 3. Which feature values drive false positives / false negatives?

`lift` = error rate within that feature value / dataset-wide rate of that error type.

**False positives** (254 legitimate URLs flagged as phishing)

| feature | value | support | errors | error_rate | lift |
|---|---|---|---|---|---|
| SSLfinal_State | -1 | 2128 | 186 | 0.087 | 2.013 |
| having_Sub_Domain | 0 | 2058 | 114 | 0.055 | 1.276 |
| Submitting_to_email | 1 | 4606 | 233 | 0.051 | 1.165 |
| Prefix_Suffix | -1 | 5148 | 254 | 0.049 | 1.136 |
| port | 1 | 4906 | 234 | 0.048 | 1.098 |
| having_At_Symbol | 1 | 4646 | 221 | 0.048 | 1.095 |
| Statistical_report | 1 | 4963 | 233 | 0.047 | 1.081 |
| DNSRecord | 1 | 4314 | 202 | 0.047 | 1.078 |

**False negatives** (313 phishing URLs missed)

| feature | value | support | errors | error_rate | lift |
|---|---|---|---|---|---|
| SSLfinal_State | 1 | 3000 | 296 | 0.099 | 1.844 |
| Prefix_Suffix | -1 | 5148 | 313 | 0.061 | 1.136 |
| having_IP_Address | 1 | 3313 | 201 | 0.061 | 1.134 |
| having_Sub_Domain | 0 | 2058 | 123 | 0.060 | 1.117 |
| having_At_Symbol | 1 | 4646 | 275 | 0.059 | 1.106 |
| Submitting_to_email | 1 | 4606 | 271 | 0.059 | 1.099 |
| port | 1 | 4906 | 285 | 0.058 | 1.086 |
| Statistical_report | 1 | 4963 | 286 | 0.058 | 1.077 |

## 4. Confident mistakes

116 errors had probability >0.9 (FP) or <0.1 (FN) - the model was sure and wrong. These are the first rows to inspect for label noise or a missing feature; the rows are saved to `error_analysis_live_confident_errors.csv`.

## 5. Is performance stable on unseen data?

Five different stratified 80/20 splits (seeds 0-4):

| seed | accuracy | precision | recall | f1 |
|---|---|---|---|---|
| 0 | 0.897 | 0.903 | 0.897 | 0.900 |
| 1 | 0.896 | 0.903 | 0.894 | 0.899 |
| 2 | 0.899 | 0.904 | 0.901 | 0.902 |
| 3 | 0.907 | 0.919 | 0.899 | 0.909 |
| 4 | 0.902 | 0.908 | 0.901 | 0.904 |

Mean accuracy **90.02% ± 0.43%**, mean F1 **90.28% ± 0.40%**.

Learning curve (does more data still help?):

| train_fraction | train_rows | test_f1 |
|---|---|---|
| 0.100 | 467 | 0.886 |
| 0.250 | 1169 | 0.887 |
| 0.500 | 2339 | 0.898 |
| 0.750 | 3509 | 0.895 |
| 1.000 | 4679 | 0.894 |

## 6. Effect of duplicate rows (data leakage)

Same model, same split seed, but duplicates kept: **92.04%** accuracy vs **90.31%** out-of-fold on de-duplicated data. The difference is leakage, not skill.

## 7. Limits of this analysis

- The dataset has no URL strings or timestamps, so URL-category slices use the encoded features and there is no temporal (train-on-old, test-on-new) evaluation. Phishing tactics drift, so real-world accuracy will likely be lower than any number here.
- Features were extracted by the dataset authors in 2014-era conditions; see `docs/MODEL_CARD.md`.