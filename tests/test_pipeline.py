import joblib
import pandas as pd


def test_artifacts_written(trained_env):
    for v in ("live", "full"):
        art = joblib.load(trained_env / "models" / f"phishguard_{v}.joblib")
        assert art["variant"] == v
        assert len(art["features"]) == (16 if v == "live" else 30)
        assert {"pipeline", "metrics", "data_report", "versions", "trained_at"} <= set(art)


def test_model_predicts_valid_probabilities(trained_env):
    art = joblib.load(trained_env / "models" / "phishguard_live.joblib")
    X = pd.DataFrame([[1] * 16, [-1] * 16], columns=art["features"])
    p = art["pipeline"].predict_proba(X)[:, 1]
    assert ((p >= 0) & (p <= 1)).all()


def test_model_beats_trivial_baseline(trained_env):
    art = joblib.load(trained_env / "models" / "phishguard_full.joblib")
    assert art["metrics"]["best_test"]["accuracy"] > 0.85  # majority-class baseline is ~0.52


def test_reports_written(trained_env):
    rep = trained_env / "reports"
    assert (rep / "metrics.json").exists() and (rep / "RESULTS.md").exists()
    assert (rep / "figures" / "full_confusion_matrix.png").exists()


def test_metrics_record_original_protocol(trained_env):
    import json
    m = json.loads((trained_env / "reports" / "metrics.json").read_text())
    assert 0.96 < m["legacy_protocol"]["accuracy"] < 0.99
    assert m["data"]["duplicate_rows_removed"] == 5206


def test_selection_does_not_use_test_set(trained_env):
    art = joblib.load(trained_env / "models" / "phishguard_full.joblib")
    cv = {n: r["cv"]["pr_auc"]["mean"] for n, r in art["metrics"]["models"].items()}
    assert art["metrics"]["best_model"] == max(cv, key=cv.get)
