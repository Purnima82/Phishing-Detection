"""URL validation and SSRF protection.

The scanner connects to whatever host the user submits (TLS handshake, DNS, WHOIS).
Without checks, anyone could make the server probe localhost or cloud-metadata
addresses (169.254.169.254). We therefore reject non-http(s) schemes, malformed input
and any host that is, or resolves to, a non-public IP address.

Known limit: a DNS-rebinding attacker can change the answer between this check and the
later connection. Mitigation would be to connect to the validated IP directly.
"""
from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlparse

MAX_URL_LENGTH = 2048
_BLOCKED_SUFFIXES = (".local", ".localhost", ".internal", ".localdomain", ".lan", ".home")


class InvalidURLError(ValueError):
    """The submitted URL is malformed or not allowed to be scanned."""


def _is_public(ip: ipaddress._BaseAddress) -> bool:
    return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast
                or ip.is_reserved or ip.is_unspecified)


def _legacy_ipv4(host: str):
    """Catch tricks like http://2130706433 or http://0x7f.1 that resolve to 127.0.0.1."""
    try:
        return ipaddress.IPv4Address(socket.inet_aton(host))
    except (OSError, ValueError):
        return None


def normalize_url(raw: str, *, block_private: bool = True, resolve: bool = False) -> str:
    """Return a safe, absolute http(s) URL or raise InvalidURLError."""
    if not isinstance(raw, str):
        raise InvalidURLError("URL must be a string")
    url = raw.strip()
    if not url:
        raise InvalidURLError("URL cannot be empty")
    if len(url) > MAX_URL_LENGTH:
        raise InvalidURLError(f"URL is longer than {MAX_URL_LENGTH} characters")
    if any(ch.isspace() or ord(ch) < 32 for ch in url):
        raise InvalidURLError("URL contains whitespace or control characters")
    if "://" not in url:
        url = "https://" + url

    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise InvalidURLError("Only http and https URLs can be scanned")
    try:
        parsed.port  # noqa: B018 - raises ValueError on a bad port
    except ValueError:
        raise InvalidURLError("URL has an invalid port") from None
    host = (parsed.hostname or "").lower()
    if not host or len(host) > 253:
        raise InvalidURLError("URL has no valid hostname")

    if block_private:
        if host == "localhost" or host.endswith(_BLOCKED_SUFFIXES):
            raise InvalidURLError("Scanning local or internal hosts is not allowed")
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            ip = _legacy_ipv4(host)
        if ip is not None and not _is_public(ip):
            raise InvalidURLError("Scanning private or reserved IP addresses is not allowed")
        if ip is None and resolve:
            try:
                infos = socket.getaddrinfo(host, None)
            except socket.gaierror:
                infos = []  # unresolvable hosts are scored (DNSRecord feature = -1), not connected to
            for info in infos:
                if not _is_public(ipaddress.ip_address(info[4][0])):
                    raise InvalidURLError("Host resolves to a private or reserved IP address")
    return url
