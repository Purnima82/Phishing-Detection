import pytest

from url_utils import InvalidURLError, normalize_url


@pytest.mark.parametrize("raw,expected", [
    ("example.com", "https://example.com"),
    ("  http://example.com/a?b=1  ", "http://example.com/a?b=1"),
    ("https://sub.example.co.uk:8443/x", "https://sub.example.co.uk:8443/x"),
])
def test_valid(raw, expected):
    assert normalize_url(raw) == expected


@pytest.mark.parametrize("raw", [
    "", "   ", "ftp://example.com", "file:///etc/passwd", "javascript:alert(1)",
    "http://exa mple.com", "http://example.com:99999", "http://", "a" * 3000,
])
def test_malformed_rejected(raw):
    with pytest.raises(InvalidURLError):
        normalize_url(raw)


@pytest.mark.parametrize("raw", [
    "http://localhost", "http://127.0.0.1", "http://10.0.0.5/admin", "http://192.168.1.1",
    "http://169.254.169.254/latest/meta-data", "http://[::1]/", "http://2130706433",
    "http://0x7f.1", "http://printer.local", "http://0.0.0.0",
])
def test_ssrf_targets_rejected(raw):
    with pytest.raises(InvalidURLError):
        normalize_url(raw)


def test_private_blocking_can_be_disabled():
    assert normalize_url("http://127.0.0.1", block_private=False) == "http://127.0.0.1"


def test_host_resolving_to_private_ip_rejected(monkeypatch):
    import socket
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("10.1.2.3", 0))])
    with pytest.raises(InvalidURLError, match="resolves"):
        normalize_url("http://innocent-looking.example", resolve=True)
