# Architecture

## Request flow (`POST /scan`)

```mermaid
sequenceDiagram
  participant C as Client
  participant API as api.py
  participant U as url_utils
  participant P as predictor.py
  participant FE as feature_engineering
  participant M as Model (.joblib)
  participant DB as SQLite
  C->>API: {"url": "..."}
  API->>P: scan(url)
  P->>U: normalize_url (scheme, length, SSRF checks)
  U-->>P: safe URL or InvalidURLError -> 422
  P->>FE: extract_features (thread, timeout) -> 30 values
  P->>M: predict_proba on the model's own feature subset
  P->>P: optional rule boost, verdict thresholds, SHAP top-5
  P-->>API: result dict
  API->>DB: save_scan
  API-->>C: ScanResponse
```

## Training flow (`python -m ml.train`)

1. `ml.data.load_raw` -> `validate_features` -> `clean` (drop duplicates, encode label, report conflicts).
2. `ml.data.make_split`: stratified 80/20, fixed seed. Every module uses this function, so splits never diverge.
3. For each variant (`full` = 30 features, `live` = 16): 5-fold stratified CV of three models on the training split; winner = best mean PR-AUC.
4. Refit winner, evaluate once on the hold-out set, save `models/phishguard_<variant>.joblib` (pipeline + feature list + metrics + library versions) and `reports/`.

## Design decisions

| Decision | Reason |
|---|---|
| One joblib artifact holding pipeline + feature list + metrics | Serving can never load a model with a mismatched scaler or column order (a v1 failure mode: separate `.pkl` files). |
| Two variants (`full`, `live`) | `full` measures what the features *could* do; `live` measures what the deployed scanner *can* do. |
| Selection by CV PR-AUC, test set touched once | Avoids optimistic bias from choosing the model on the test set; PR-AUC suits a task where the cost of missed phishing and false alarms differs. |
| Abstain band 0.30-0.70 = "Suspicious" | Selective prediction: higher accuracy on the URLs the model commits to. Coverage/accuracy are reported in `RESULTS.md`. |
| Feature extraction in a worker thread with timeout | WHOIS/DNS calls can hang; the API must not. |
| SSRF guard in `url_utils` | The scanner connects to user-supplied hosts; localhost, private ranges, metadata IPs and decimal/hex IP tricks are rejected. DNS rebinding is a documented residual risk. |
| Config via environment (`config.py`) | Same code runs locally, in CI and on Render; no secrets or URLs hard-coded. |
