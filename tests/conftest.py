"""Shared fixtures. A tiny model is trained once per test session into a temp folder."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def trained_env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("phishguard")
    os.environ["PHISHGUARD_MODEL_DIR"] = str(tmp / "models")
    os.environ["PHISHGUARD_REPORT_DIR"] = str(tmp / "reports")
    os.environ["PHISHGUARD_DB"] = str(tmp / "history.db")
    os.environ["PHISHGUARD_BLOCK_PRIVATE"] = "true"
    from ml import train
    train.main(["--fast", "--variants", "live", "full"])
    yield tmp
    for k in ("PHISHGUARD_MODEL_DIR", "PHISHGUARD_REPORT_DIR", "PHISHGUARD_DB", "PHISHGUARD_BLOCK_PRIVATE"):
        os.environ.pop(k, None)


NETWORK_FUNCS = ["_SSLfinal_State", "_Domain_registeration_length", "_age_of_domain", "_DNSRecord"]


@pytest.fixture
def offline(monkeypatch):
    """Replace every function in feature_engineering that touches the network."""
    import feature_engineering as fe
    for name in NETWORK_FUNCS:
        monkeypatch.setattr(fe, name, lambda url: 1)
    return fe
