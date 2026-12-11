#!/usr/bin/env python3
"""Security, SSRF allowlist + DNS public-IP pinning, input target normalization, and PII scrubbing."""

from __future__ import annotations

from dataclasses import dataclass
import ipaddress
import re
import socket
from typing import Any
import urllib.parse

# Strict outbound host allowlist: ONLY official Apple iTunes & Google Play / Consent hosts.
ALLOWED_STORE_HOSTS: frozenset[str] = frozenset(
    {
        "itunes.apple.com",
        "play.google.com",
        "consent.google.com",
    }
)

MAX_COUNTRIES = 10
DEFAULT_COUNTRIES: tuple[str, ...] = ("us",)
DEFAULT_MAX_REVIEWS_PER_APP = 20
MAX_REVIEWS_PER_APP_CAP = 1000
DEFAULT_MIN_SAMPLE_PER_VERSION = 30
MAX_MIN_SAMPLE_PER_VERSION = 500

_IOS_ID_RE = re.compile(r"^\d{5,15}$")
_GP_PKG_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)+$")
_COUNTRY_CODE_RE = re.compile(r"^[a-z]{2}$")
_APPS_APPLE_URL_ID_RE = re.compile(r"/id(\d{5,15})(?:[/?#]|$)", re.IGNORECASE)

# PII scrubbing patterns (emails, international/local phones, LinkedIn person URLs).
# Carefully avoids clobbering dotted version numbers (e.g. 9.1.90.2270) or currency amounts ($9.99).
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_LINKEDIN_PERSON_RE = re.compile(
    r"https?://(?:[a-z]{2,3}\.)?linkedin\.com/in/[A-Za-z0-9_%\-]+/?(?:\?[^\s<>)\"']*)?",
    re.IGNORECASE,
)
_INTL_PHONE_RE = re.compile(r"(?<!\w)\+\d{1,3}(?:[\s-]?\(?\d{1,5}\)?){2,5}(?!\w)")
_HYPHEN_SPACE_PHONE_RE = re.compile(
    r"(?<!\$)(?<!\d)(?:\(\d{2,4}\)\s*\d{3,4}[\s-]\d{3,4}|\d{3,4}[\s-]\d{3,4}[\s-]\d{3,4})(?!\d)"
)
_BARE_VN_PHONE_RE = re.compile(r"(?<!\d)(?<!\.)0(?:3|5|7|8|9)\d{8}(?!\d)(?!\.)")

_AUTHOR_PII_KEYS: frozenset[str] = frozenset(
    {
        "author",
        "author_name",
        "author_id",
        "author_uri",
        "author_avatar",
        "user_name",
        "user_id",
        "reviewer_name",
        "reviewer_id",
        "email",
        "phone",
    }
)

ResolvedTarget = tuple[int, int, int, tuple[Any, ...]]
DNS_RESOLVER: Any = None


@dataclass(frozen=True)
class AppTarget:
    """Normalized dual-store or single-store mobile app target."""

    name: str
    ios_app_id: str | None = None
    google_play_id: str | None = None
    countries: tuple[str, ...] | None = None

    @property
    def canonical_key(self) -> str:
        parts: list[str] = []
        if self.ios_app_id:
            parts.append(f"ios_{self.ios_app_id}")
        if self.google_play_id:
            parts.append(f"gp_{self.google_play_id.lower()}")
        if not parts:
            parts.append(re.sub(r"[^A-Za-z0-9_.-]+", "_", self.name.lower()) or "unknown")
        return "__".join(parts)

    @property
    def display_name(self) -> str:
        return self.name or self.ios_app_id or self.google_play_id or "unknown"


def is_valid_ios_app_id(raw_id: Any) -> bool:
    if isinstance(raw_id, int) and not isinstance(raw_id, bool):
        raw_id = str(raw_id)
    if not isinstance(raw_id, str):
        return False
    return bool(_IOS_ID_RE.match(raw_id.strip()))


def is_valid_google_play_id(raw_pkg: Any) -> bool:
    if not isinstance(raw_pkg, str):
        return False
    cleaned = raw_pkg.strip()
    if len(cleaned) > 160 or ".." in cleaned:
        return False
    return bool(_GP_PKG_RE.match(cleaned))


def normalize_countries(
    raw_countries: Any,
    *,
    default: tuple[str, ...] = DEFAULT_COUNTRIES,
) -> list[str]:
    """Normalize and cap storefront country codes (default ['us'], maximum 10)."""
    if raw_countries is None:
        return list(default)
    if isinstance(raw_countries, str):
        items: list[Any] = [p.strip() for p in raw_countries.split(",") if p.strip()]
    elif isinstance(raw_countries, (list, tuple)):
        items = list(raw_countries)
    else:
        raise ValueError("countries must be an array of 2-letter ISO country codes")

    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, str):
            raise ValueError(f"Invalid country code: {item!r}")
        code = item.strip().lower()
        if not code:
            continue
        if not _COUNTRY_CODE_RE.match(code):
            raise ValueError(f"Invalid 2-letter country code: {item!r}")
        if code not in seen:
            seen.add(code)
            out.append(code)
            if len(out) >= MAX_COUNTRIES:
                break

    return out if out else list(default)


def coerce_bounded_int(
    raw: Any,
    *,
    default: int,
    minimum: int,
    maximum: int,
    name: str,
) -> int:
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        if isinstance(raw, str) and raw.strip().isdigit():
            val = int(raw.strip())
        else:
            raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    else:
        val = int(raw)
        if isinstance(raw, float) and raw != float(val):
            raise ValueError(f"{name} must be an integer")
    if val < minimum or val > maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}, got {val}")
    return val


def _extract_ids_from_string(text: str) -> tuple[str | None, str | None, str]:
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Empty app target string")

    # App Store URL
    if "apps.apple.com" in cleaned.lower() or "itunes.apple.com" in cleaned.lower():
        m = _APPS_APPLE_URL_ID_RE.search(cleaned)
        if m:
            return m.group(1), None, m.group(1)

    # Google Play URL
    if "play.google.com" in cleaned.lower():
        parsed = urllib.parse.urlparse(cleaned if "://" in cleaned else f"https://{cleaned}")
        qs = urllib.parse.parse_qs(parsed.query)
        pkg = (qs.get("id") or [""])[0].strip()
        if is_valid_google_play_id(pkg):
            return None, pkg, pkg

    if is_valid_ios_app_id(cleaned):
        return cleaned, None, cleaned

    if is_valid_google_play_id(cleaned):
        return None, cleaned, cleaned

    raise ValueError(
        f"Unrecognized app target {text!r}; provide iosAppId (numeric), googlePlayId (package), or store URL"
    )


def normalize_app_target(raw_app: Any) -> AppTarget:
    """Normalize a structured dict or string/URL into an AppTarget."""
    if isinstance(raw_app, AppTarget):
        return raw_app

    if isinstance(raw_app, int) and not isinstance(raw_app, bool):
        raw_app = str(raw_app)

    if isinstance(raw_app, str):
        ios_id, gp_id, fallback_name = _extract_ids_from_string(raw_app)
        return AppTarget(name=fallback_name, ios_app_id=ios_id, google_play_id=gp_id)

    if isinstance(raw_app, dict):
        raw_ios = (
            raw_app.get("iosAppId")
            or raw_app.get("ios_app_id")
            or raw_app.get("appStoreId")
            or raw_app.get("appleId")
        )
        raw_gp = (
            raw_app.get("googlePlayId")
            or raw_app.get("google_play_id")
            or raw_app.get("androidPackage")
            or raw_app.get("packageName")
        )

        ios_id: str | None = None
        if raw_ios is not None and str(raw_ios).strip():
            s_ios = str(raw_ios).strip()
            if "://" in s_ios or "apps.apple.com" in s_ios.lower():
                parsed_ios, _, _ = _extract_ids_from_string(s_ios)
                s_ios = parsed_ios or s_ios
            if not is_valid_ios_app_id(s_ios):
                raise ValueError(f"Invalid iosAppId: {raw_ios!r}")
            ios_id = s_ios

        gp_id: str | None = None
        if raw_gp is not None and str(raw_gp).strip():
            s_gp = str(raw_gp).strip()
            if "://" in s_gp or "play.google.com" in s_gp.lower():
                _, parsed_gp, _ = _extract_ids_from_string(s_gp)
                s_gp = parsed_gp or s_gp
            if not is_valid_google_play_id(s_gp):
                raise ValueError(f"Invalid googlePlayId: {raw_gp!r}")
            gp_id = s_gp

        if not ios_id and not gp_id:
            raise ValueError("App entry must specify at least one of 'iosAppId' or 'googlePlayId'")

        raw_name = raw_app.get("name") or raw_app.get("appName") or ""
        name = str(raw_name).strip() if isinstance(raw_name, str) else ""
        if not name:
            name = gp_id or ios_id or "app"

        per_app_countries = None
        if raw_app.get("countries") is not None:
            per_app_countries = tuple(normalize_countries(raw_app.get("countries")))

        return AppTarget(
            name=name,
            ios_app_id=ios_id,
            google_play_id=gp_id,
            countries=per_app_countries,
        )

    raise ValueError(f"Invalid app target entry: {raw_app!r}")


def scrub_pii_text(text: str | None) -> str:
    """Remove emails, phone numbers, and personal profile URLs while preserving app versions and prices."""
    if not text:
        return ""
    cleaned = _LINKEDIN_PERSON_RE.sub("[REDACTED_PROFILE]", str(text))
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _INTL_PHONE_RE.sub(
        lambda m: "[REDACTED_PHONE]" if 7 <= sum(ch.isdigit() for ch in m.group(0)) <= 15 else m.group(0),
        cleaned,
    )
    cleaned = _HYPHEN_SPACE_PHONE_RE.sub(
        lambda m: "[REDACTED_PHONE]" if 7 <= sum(ch.isdigit() for ch in m.group(0)) <= 15 else m.group(0),
        cleaned,
    )
    cleaned = _BARE_VN_PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    return cleaned


def strip_author_pii(obj: Any) -> Any:
    """Recursively drop any author/reviewer identity keys from structured dictionaries."""
    if isinstance(obj, dict):
        return {
            k: strip_author_pii(v)
            for k, v in obj.items()
            if str(k).strip().lower() not in _AUTHOR_PII_KEYS
        }
    if isinstance(obj, list):
        return [strip_author_pii(item) for item in obj]
    return obj


def _is_global_public_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True iff IP is globally routable public unicast."""
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        if not _is_global_public_ip(ip_obj.ipv4_mapped):
            return False
    return bool(
        ip_obj.is_global
        and not ip_obj.is_multicast
        and not ip_obj.is_private
        and not ip_obj.is_loopback
        and not ip_obj.is_link_local
        and not ip_obj.is_reserved
        and not ip_obj.is_unspecified
    )


def validate_and_resolve_store_url(url: str) -> tuple[bool, str, tuple[ResolvedTarget, ...]]:
    """Enforce HTTPS + strict store host allowlist + DNS public-IP resolution (SSRF-safe)."""
    try:
        parsed = urllib.parse.urlparse(url)
    except Exception as exc:
        return False, f"Invalid URL: {exc}", ()

    if parsed.scheme != "https":
        return False, f"Only HTTPS is permitted, got scheme={parsed.scheme!r}", ()
    if parsed.username is not None or parsed.password is not None:
        return False, "Embedded URL credentials are forbidden", ()

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if host not in ALLOWED_STORE_HOSTS:
        return False, f"Host {host!r} is not in ALLOWED_STORE_HOSTS", ()

    try:
        explicit_port = parsed.port
    except ValueError as exc:
        return False, f"Invalid port: {exc}", ()
    port = explicit_port if explicit_port is not None else 443
    if port != 443:
        return False, f"Non-443 port {port} blocked for store hosts", ()

    try:
        infos = (DNS_RESOLVER or socket.getaddrinfo)(host, port, 0, socket.SOCK_STREAM)
    except Exception as exc:
        return False, f"DNS resolution failed for {host}: {exc}", ()

    if not infos:
        return False, f"DNS resolution returned no addresses for {host}", ()

    validated: list[ResolvedTarget] = []
    seen: set[tuple[int, str, int]] = set()
    for family, socktype, proto, _, sockaddr in infos:
        ip_str = str(sockaddr[0]).split("%")[0]
        try:
            ip_obj = ipaddress.ip_address(ip_str)
        except ValueError:
            return False, f"Invalid resolved IP: {ip_str}", ()
        if not _is_global_public_ip(ip_obj):
            return False, f"Blocked non-public IP {ip_str} for {host}", ()
        dedup_key = (family, ip_str, int(sockaddr[1]) if len(sockaddr) > 1 else port)
        if dedup_key not in seen:
            seen.add(dedup_key)
            validated.append((family, socktype, proto, sockaddr))

    validated.sort(key=lambda item: 0 if item[0] == socket.AF_INET else 1)
    return True, "", tuple(validated)
