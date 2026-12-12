"""Central configuration for PhishGuard AI.

Every value has a safe default and can be overridden with an environment
variable, so the same code runs locally, in CI and on Render without edits.
`get_settings()` re-reads the environment on every call, which keeps tests
simple (set an env var, call get_settings(), done).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # paths
    data_path: Path
    model_dir: Path
    report_dir: Path
    db_path: Path
    # modelling
    random_state: int
    test_size: float
    cv_folds: int
    # serving
    model_variant: str          # "live" (default) or "full"
    phishing_threshold: float   # risk >= this  -> Phishing
    safe_threshold: float       # risk <= this  -> Legitimate
    enable_rule_boost: bool
    enable_explanations: bool
    block_private_hosts: bool   # SSRF protection for the URL scanner
    scan_timeout_seconds: float
    cors_origins: tuple[str, ...]
    admin_token: str            # empty = DELETE /history disabled
    keep_alive_url: str         # empty = no keep-alive pings
    log_level: str


def get_settings() -> Settings:
    env = os.getenv
    return Settings(
        data_path=Path(env("PHISHGUARD_DATA", BASE_DIR / "Training_Dataset.arff")),
        model_dir=Path(env("PHISHGUARD_MODEL_DIR", BASE_DIR / "models")),
        report_dir=Path(env("PHISHGUARD_REPORT_DIR", BASE_DIR / "reports")),
        db_path=Path(env("PHISHGUARD_DB", BASE_DIR / "history.db")),
        random_state=int(env("PHISHGUARD_SEED", "42")),
        test_size=float(env("PHISHGUARD_TEST_SIZE", "0.2")),
        cv_folds=int(env("PHISHGUARD_CV_FOLDS", "5")),
        model_variant=env("PHISHGUARD_VARIANT", "live"),
        phishing_threshold=float(env("PHISHGUARD_PHISHING_THRESHOLD", "0.70")),
        safe_threshold=float(env("PHISHGUARD_SAFE_THRESHOLD", "0.30")),
        enable_rule_boost=_bool("PHISHGUARD_RULE_BOOST", True),
        enable_explanations=_bool("PHISHGUARD_EXPLANATIONS", True),
        block_private_hosts=_bool("PHISHGUARD_BLOCK_PRIVATE", True),
        scan_timeout_seconds=float(env("PHISHGUARD_SCAN_TIMEOUT", "20")),
        cors_origins=tuple(o.strip() for o in env("PHISHGUARD_CORS", "*").split(",") if o.strip()),
        admin_token=env("PHISHGUARD_ADMIN_TOKEN", ""),
        keep_alive_url=env("PHISHGUARD_KEEP_ALIVE_URL", ""),
        log_level=env("PHISHGUARD_LOG_LEVEL", "INFO").upper(),
    )
