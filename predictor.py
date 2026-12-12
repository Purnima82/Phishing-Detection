"""Prediction service shared by the FastAPI backend (and usable from Streamlit).

    from predictor import Predictor
    result = Predictor().scan("https://example.com")
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

import joblib
import pandas as pd

from config import Settings, get_settings
from feature_engineering import FEATURE_COLUMNS, extra_security_checks, extract_features
from logging_config import get_logger
from ml.schema import STUBBED_FEATURES
from url_utils import normalize_url

log = get_logger(__name__)
_POOL = ThreadPoolExecutor(max_workers=4)


class ModelNotFoundError(RuntimeError):
    pass


class ScanTimeoutError(RuntimeError):
    pass


class Predictor:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or get_settings()
        path = self.s.model_dir / f"phishguard_{self.s.model_variant}.joblib"
        if not path.exists():
            raise ModelNotFoundError(
                f"Model artifact not found: {path}. Run `python -m ml.train` first."
            )
        art = joblib.load(path)
        self.pipeline = art["pipeline"]
        self.features: list[str] = art["features"]
        self.variant: str = art["variant"]
        self.model_name: str = art["model_name"]
        self.metrics: dict = art["metrics"]
        self.trained_at: str = art["trained_at"]
        self._explainer = self._build_explainer()
        log.info("Loaded %s (%s variant, %d features)", self.model_name, self.variant, len(self.features))

    # -- explainability -------------------------------------------------------
    def _build_explainer(self):
        if not self.s.enable_explanations:
            return None
        try:
            import shap
            clf = self.pipeline.named_steps["clf"] if hasattr(self.pipeline, "named_steps") else self.pipeline
            if type(clf).__name__ in {"XGBClassifier", "RandomForestClassifier"}:
                return shap.TreeExplainer(clf)
        except Exception as exc:  # shap is optional at runtime
            log.warning("Explanations disabled: %s", exc)
        return None

    def explain(self, frame: pd.DataFrame, top_k: int = 5) -> list[dict]:
        if self._explainer is None:
            return []
        values = self._explainer.shap_values(frame)
        values = values[..., 1] if getattr(values, "ndim", 2) == 3 else values
        row = values[0]
        order = sorted(range(len(row)), key=lambda i: -abs(row[i]))[:top_k]
        return [{"feature": self.features[i], "value": int(frame.iloc[0, i]),
                 "contribution": round(float(row[i]), 4),
                 "pushes_toward": "phishing" if row[i] > 0 else "legitimate"} for i in order]

    # -- prediction -----------------------------------------------------------
    def predict_features(self, feats: dict[str, int]) -> tuple[float, pd.DataFrame]:
        frame = pd.DataFrame([[feats[c] for c in self.features]], columns=self.features)
        return float(self.pipeline.predict_proba(frame)[0, 1]), frame

    def verdict(self, risk: float) -> str:
        if risk >= self.s.phishing_threshold:
            return "Phishing"
        if risk <= self.s.safe_threshold:
            return "Legitimate"
        return "Suspicious"

    def scan(self, raw_url: str) -> dict:
        url = normalize_url(raw_url, block_private=self.s.block_private_hosts, resolve=self.s.block_private_hosts)
        future = _POOL.submit(extract_features, url)
        try:
            values = future.result(timeout=self.s.scan_timeout_seconds)
        except FutureTimeout:
            future.cancel()
            raise ScanTimeoutError(f"Feature extraction exceeded {self.s.scan_timeout_seconds:.0f}s") from None
        feats = dict(zip(FEATURE_COLUMNS, values, strict=True))

        ml_p, frame = self.predict_features(feats)
        boost = float(extra_security_checks(url)) if self.s.enable_rule_boost else 0.0
        risk = min(ml_p + boost, 1.0)

        warnings = []
        if self.variant == "full":
            warnings.append(f"{len(STUBBED_FEATURES)} of 30 features are placeholders in live scans; "
                            "use the 'live' model variant for realistic confidence.")
        if boost:
            warnings.append("Rule-based boost applied; it has not been validated on labelled URLs.")

        return {
            "url": url, "verdict": self.verdict(risk), "risk_score": round(risk, 4),
            "ml_probability": round(ml_p, 4), "rule_boost": round(boost, 4),
            "features": feats, "safe": self.verdict(risk) == "Legitimate",
            "model": {"name": self.model_name, "variant": self.variant, "n_features": len(self.features)},
            "stubbed_features": STUBBED_FEATURES if self.variant == "full" else [],
            "explanations": self.explain(frame), "warnings": warnings,
        }
