# Error analysis - `full` variant (XGBoost)

Out-of-fold predictions on 5,849 de-duplicated URLs (5-fold, every row scored by a model that never saw it).

## 1. Overall

- Accuracy **95.23%**, false positives **129** (FPR 4.56% - legitimate sites flagged), false negatives **150** (FNR 4.97% - phishing missed).
- Irreducible floor: 128 rows share their exact feature vector with a row of the opposite label, so *no* model on these features can beat **1.09%** error.

## 2. Does performance differ across URL categories?

| feature | segment | n | phishing_share | accuracy | FPR | FNR |
|---|---|---|---|---|---|---|
| SSLfinal_State | coded legitimate (+1) | 3000 | 15% | 94.3% | 2.3% | 25.6% |
| SSLfinal_State | coded suspicious (0) | 721 | 99% | 99.7% | 28.6% | 0.0% |
| SSLfinal_State | coded phishing (-1) | 2128 | 88% | 95.0% | 26.1% | 2.0% |
| URL_Length | coded legitimate (+1) | 1075 | 45% | 96.5% | 1.9% | 5.6% |
| URL_Length | coded suspicious (0) | 96 | 61% | 99.0% | 0.0% | 1.7% |
| URL_Length | coded phishing (-1) | 4678 | 53% | 94.9% | 5.4% | 4.9% |
| having_Sub_Domain | coded legitimate (+1) | 2088 | 26% | 95.1% | 2.9% | 10.6% |
| having_Sub_Domain | coded suspicious (0) | 2058 | 69% | 95.2% | 7.9% | 3.4% |
| having_Sub_Domain | coded phishing (-1) | 1703 | 61% | 95.4% | 5.3% | 4.1% |
| Prefix_Suffix | coded legitimate (+1) | 701 | 0% | 100.0% | 0.0% | n/a |
| Prefix_Suffix | coded phishing (-1) | 5148 | 59% | 94.6% | 6.1% | 5.0% |
| Shortining_Service | coded legitimate (+1) | 5031 | 53% | 94.9% | 5.3% | 4.9% |
| Shortining_Service | coded phishing (-1) | 818 | 42% | 97.3% | 0.6% | 5.5% |
| having_IP_Address | coded legitimate (+1) | 3313 | 47% | 94.7% | 4.8% | 5.8% |
| having_IP_Address | coded phishing (-1) | 2536 | 58% | 95.9% | 4.2% | 4.1% |

## 3. Which feature values drive false positives / false negatives?

`lift` = error rate within that feature value / dataset-wide rate of that error type.

**False positives** (129 legitimate URLs flagged as phishing)

| feature | value | support | errors | error_rate | lift |
|---|---|---|---|---|---|
| URL_of_Anchor | 0 | 2655 | 121 | 0.046 | 2.066 |
| web_traffic | 0 | 1539 | 62 | 0.040 | 1.827 |
| Links_in_tags | -1 | 2225 | 73 | 0.033 | 1.488 |
| SSLfinal_State | -1 | 2128 | 69 | 0.032 | 1.470 |
| SFH | -1 | 4375 | 123 | 0.028 | 1.275 |
| Submitting_to_email | 1 | 4606 | 120 | 0.026 | 1.181 |
| Favicon | 1 | 4626 | 120 | 0.026 | 1.176 |
| Abnormal_URL | 1 | 4908 | 126 | 0.026 | 1.164 |

**False negatives** (150 phishing URLs missed)

| feature | value | support | errors | error_rate | lift |
|---|---|---|---|---|---|
| URL_of_Anchor | 0 | 2655 | 134 | 0.050 | 1.968 |
| SSLfinal_State | 1 | 3000 | 113 | 0.038 | 1.469 |
| web_traffic | 0 | 1539 | 53 | 0.034 | 1.343 |
| Request_URL | 1 | 3278 | 103 | 0.031 | 1.225 |
| SFH | -1 | 4375 | 132 | 0.030 | 1.176 |
| Submitting_to_email | 1 | 4606 | 137 | 0.030 | 1.160 |
| Links_in_tags | -1 | 2225 | 66 | 0.030 | 1.157 |
| web_traffic | 1 | 2839 | 83 | 0.029 | 1.140 |

## 4. Confident mistakes

32 errors had probability >0.9 (FP) or <0.1 (FN) - the model was sure and wrong. These are the first rows to inspect for label noise or a missing feature; the rows are saved to `error_analysis_full_confident_errors.csv`.

## 5. Is performance stable on unseen data?

Five different stratified 80/20 splits (seeds 0-4):

| seed | accuracy | precision | recall | f1 |
|---|---|---|---|---|
| 0 | 0.963 | 0.967 | 0.962 | 0.964 |
| 1 | 0.938 | 0.942 | 0.937 | 0.939 |
| 2 | 0.959 | 0.957 | 0.964 | 0.960 |
| 3 | 0.954 | 0.957 | 0.954 | 0.955 |
| 4 | 0.946 | 0.949 | 0.947 | 0.948 |

Mean accuracy **95.20% ± 1.02%**, mean F1 **95.34% ± 1.00%**.

Learning curve (does more data still help?):

| train_fraction | train_rows | test_f1 |
|---|---|---|
| 0.100 | 467 | 0.934 |
| 0.250 | 1169 | 0.940 |
| 0.500 | 2339 | 0.944 |
| 0.750 | 3509 | 0.954 |
| 1.000 | 4679 | 0.955 |

## 6. Effect of duplicate rows (data leakage)

Same model, same split seed, but duplicates kept: **97.15%** accuracy vs **95.23%** out-of-fold on de-duplicated data. The difference is leakage, not skill.

## 7. Limits of this analysis

- The dataset has no URL strings or timestamps, so URL-category slices use the encoded features and there is no temporal (train-on-old, test-on-new) evaluation. Phishing tactics drift, so real-world accuracy will likely be lower than any number here.
- Features were extracted by the dataset authors in 2014-era conditions; see `docs/MODEL_CARD.md`.