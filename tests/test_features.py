import pytest

from ml.schema import FEATURE_COLUMNS, STUBBED_FEATURES

URLS = [
    "http://192.168.0.1/login", "https://www.google.com", "http://bit.ly/abc123",
    "https://secure-paypal-login.verify-account.example.tk/update?id=1",
    "http://user@evil.example/path//redirect", "https://a.b.c.d.e.example.com:8080/",
    "https://example.com/" + "x" * 90, "http://example.com:3306", "http://https-secure.example.com",
]


def test_returns_30_valid_values(offline):
    for u in URLS:
        vals = offline.extract_features(u)
        assert len(vals) == 30
        assert set(vals) <= {-1, 0, 1}


def test_stubbed_list_matches_reality(offline):
    """Guards the train/serve-skew documentation: stubbed columns must be constant across any
    URL, and every other column must actually vary. Fails if someone implements a feature (or
    breaks one) without updating ml/schema.py."""
    rows = [offline.extract_features(u) for u in URLS]
    for i, col in enumerate(FEATURE_COLUMNS):
        varies = len({r[i] for r in rows}) > 1
        if col in STUBBED_FEATURES:
            assert not varies, f"{col} now varies - remove it from STUBBED_FEATURES"
        else:
            assert varies or col in {"Submitting_to_email", "DNSRecord", "SSLfinal_State",
                                      "Domain_registeration_length", "age_of_domain"}, \
                f"{col} is constant - add it to STUBBED_FEATURES or extend URLS"


def test_rule_boost_bounded(offline):
    for u in URLS:
        assert 0.0 <= offline.extra_security_checks(u) <= 0.40


@pytest.mark.parametrize("url,col,expected", [
    ("http://192.168.0.1/login", "having_IP_Address", -1),
    ("https://www.google.com", "having_IP_Address", 1),
    ("http://bit.ly/abc", "Shortining_Service", -1),
    ("http://a@b.com", "having_At_Symbol", -1),
    ("https://my-bank.com", "Prefix_Suffix", -1),
])
def test_individual_features(offline, url, col, expected):
    assert offline.extract_features(url)[FEATURE_COLUMNS.index(col)] == expected


def test_slow_network_lookup_cannot_hang_a_scan(monkeypatch):
    """A WHOIS/DNS call that never returns must not block the scan: it counts as -1."""
    import time

    import feature_engineering as fe
    monkeypatch.setattr(fe, "NETWORK_DEADLINE", 1)
    monkeypatch.setattr(fe, "_Domain_registeration_length", lambda url: time.sleep(5) or 1)
    monkeypatch.setattr(fe, "_age_of_domain", lambda url: time.sleep(5) or 1)
    monkeypatch.setattr(fe, "_SSLfinal_State", lambda url: 1)
    monkeypatch.setattr(fe, "_DNSRecord", lambda url: 1)
    start = time.monotonic()
    vals = fe.extract_features("http://slow.example.tk")
    assert time.monotonic() - start < 3
    assert vals[FEATURE_COLUMNS.index("Domain_registeration_length")] == -1
    assert vals[FEATURE_COLUMNS.index("age_of_domain")] == -1
    assert vals[FEATURE_COLUMNS.index("SSLfinal_State")] == 1
