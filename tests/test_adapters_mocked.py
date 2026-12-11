#!/usr/bin/env python3
"""Offline mocked-HTTP unit tests for iOS RSS, Google Play ds:5/ds:10/oCPfdb, rate limiting, and Circuit Breaker."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest
import urllib.parse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.google_play_adapter import build_ocpfdb_form_payload, extract_google_play_app  # noqa: E402
from src.http_client import RedirectBlockedError, StoreHttpClient, TokenBucketRateLimiter  # noqa: E402
from src.ios_adapter import extract_ios_app  # noqa: E402


def _make_reader(text: str):
    data = text.encode("utf-8")
    pos = [0]

    def read_fn(n: int) -> bytes:
        out = data[pos[0] : pos[0] + n]
        pos[0] += len(out)
        return out

    return read_fn


def _gp_html(ds5_obj: object | None, ds10_obj: object | None) -> str:
    parts = ["<html><head><title>App</title></head><body>"]
    if ds5_obj is not None:
        parts.append(
            "<script>AF_initDataCallback({key: 'ds:5', hash: '1', data:"
            + json.dumps(ds5_obj)
            + ", sideChannel: {}});</script>"
        )
    if ds10_obj is not None:
        parts.append(
            "<script>AF_initDataCallback({key: 'ds:10', hash: '2', data:"
            + json.dumps(ds10_obj)
            + ", sideChannel: {}});</script>"
        )
    parts.append("</body></html>")
    return "".join(parts)


def _sample_ds5(title: str = "Spotify", *, with_histogram: bool = True) -> list[object]:
    block: list[object] = [None] * 70
    block[0] = [title]
    block[68] = ["Spotify AB"]
    if with_histogram:
        block[51] = [
            ["4.3", 4.35],
            [None, ["100", 100], ["50", 50], ["80", 80], ["200", 200], ["1000", 1000]],
            ["1,430", 1430],
            ["500", 500],
        ]
    return [[[]], [None, None, block]]


def _sample_gp_review(rid: str, rating: int, text: str, version: str | None = "9.2.1", ts: int = 1796800000) -> list[object]:
    return [
        rid,
        ["Private Reviewer Name", [None, 2]],
        rating,
        None,
        text,
        [ts, 0],
        3,
        ["Dev Team", "Reply contact dev@example.com +1 415-555-0199", [ts + 100, 0]],
        None,
        ["999999999999", "Private Reviewer Name"],
        version,
    ]


def _ocpfdb_wire(items: list[object], next_tok: str | None = None) -> str:
    inner = json.dumps([items, [None, next_tok] if next_tok else None])
    outer = json.dumps([["wrb.fr", "oCPfdb", inner, None, None, None, "generic"]])
    # Real batchexecute body: anti-XSSI prefix, a length line, then ONE json line = list of rows [["wrb.fr", rpc, payload, ...], ...]
    return ")]}'\n\n" + str(len(outer)) + "\n" + outer


class MockedAdaptersTests(unittest.TestCase):
    def test_ios_lookup_not_found_and_rss_dict_none_empty_400(self) -> None:
        calls: list[str] = []

        def transport(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
            calls.append(url)
            if "id=999999999" in url:
                return 200, {}, _make_reader(json.dumps({"resultCount": 0, "results": []})), lambda: None
            if "itunes.apple.com/lookup?id=6791751575" in url:
                return (
                    200,
                    {},
                    _make_reader(
                        json.dumps(
                            {
                                "resultCount": 1,
                                "results": [{"trackName": "ZenNotes", "version": "1.13.0", "averageUserRating": 4.8, "userRatingCount": 13}],
                            }
                        )
                    ),
                    lambda: None,
                )
            if "/us/rss/customerreviews/page=1/id=6791751575" in url:
                # Single dict entry (not list!) with PII
                doc = {
                    "feed": {
                        "entry": {
                            "author": {"name": {"label": "Secret Author"}, "uri": {"label": "https://itunes.apple.com/us/reviews/id1"}},
                            "im:rating": {"label": "2"},
                            "im:version": {"label": "1.13.0"},
                            "id": {"label": "rev1"},
                            "title": {"label": "Crash"},
                            "content": {"label": "Crashes on launch! Reach me at user@example.com"},
                            "updated": {"label": "2026-12-01T10:00:00-07:00"},
                            "im:voteSum": {"label": "1"},
                        }
                    }
                }
                return 200, {}, _make_reader(json.dumps(doc)), lambda: None
            if "/us/rss/customerreviews/page=2/id=6791751575" in url:
                # feed.entry is None!
                return 200, {}, _make_reader(json.dumps({"feed": {"entry": None}})), lambda: None
            if "/gb/rss/customerreviews/page=1/id=6791751575" in url:
                # 200 empty body
                return 200, {}, _make_reader(""), lambda: None
            if "/fr/rss/customerreviews/page=1/id=6791751575" in url:
                # HTTP 400 (like Apple page 11 limit)
                return 400, {}, _make_reader(""), lambda: None
            return 404, {}, _make_reader(""), lambda: None

        client = StoreHttpClient(rate_limiter=TokenBucketRateLimiter(max_rps=1000.0), transport=transport)

        not_found = extract_ios_app(client, "999999999", countries=["us"])
        self.assertEqual(not_found.status, "app_not_found")
        self.assertEqual(not_found.reviews, [])
        self.assertEqual(len([u for u in calls if "999999999" in u]), 1)

        # Pass >10 countries; must cap cleanly at 10
        many_countries = ["us", "gb", "fr", "de", "jp", "kr", "vn", "au", "ca", "in", "br", "mx"]
        res = extract_ios_app(client, "6791751575", countries=many_countries, max_reviews=20)
        self.assertEqual(len(res.countries_queried), 10)
        self.assertEqual(res.status, "extracted")
        self.assertEqual(len(res.reviews), 1)
        rev = res.reviews[0]
        self.assertEqual(rev["category"], "crash_freeze")
        self.assertNotIn("user@example.com", rev["text"])
        self.assertNotIn("author", rev)
        self.assertNotIn("author_name", rev)

    def test_ios_stops_at_page_10_and_handles_http_400_on_page_11(self) -> None:
        pages_seen: list[str] = []

        def transport(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
            pages_seen.append(url)
            if "lookup" in url:
                return 200, {}, _make_reader(json.dumps({"resultCount": 1, "results": [{"trackName": "BigApp"}]})), lambda: None
            if "page=11" in url:
                return 400, {}, _make_reader(""), lambda: None
            # Return 1 unique review per page across pages 1..10
            p = url.split("page=")[1].split("/")[0]
            entries = [
                {
                    "im:rating": {"label": "5"},
                    "im:version": {"label": "1.0"},
                    "id": {"label": f"id_{p}_{i}"},
                    "title": {"label": "Ok"},
                    "content": {"label": "Works fine"},
                    "updated": {"label": "2026-12-01T00:00:00Z"},
                }
                for i in range(5)
            ]
            return 200, {}, _make_reader(json.dumps({"feed": {"entry": entries}})), lambda: None

        client = StoreHttpClient(rate_limiter=TokenBucketRateLimiter(max_rps=1000.0), transport=transport)
        res = extract_ios_app(client, "324684580", countries=["us"], max_reviews=500)
        self.assertEqual(res.pages_fetched, 10)
        self.assertEqual(len(res.reviews), 50)
        self.assertFalse(any("page=11" in u for u in pages_seen))

    def test_google_play_404_consent_redirect_ds5_ds10_and_ocpfdb_1null(self) -> None:
        seen_requests: list[tuple[str, str, dict[str, str], str]] = []

        def transport(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
            body_s = body.decode("utf-8") if body else ""
            seen_requests.append((method, url, headers, body_s))
            if "id=com.missing.app" in url:
                return 404, {}, _make_reader("Not Found"), lambda: None

            if "play.google.com/store/apps/details" in url:
                if "consent_done=1" not in headers.get("Cookie", ""):
                    # Simulate redirect to consent.google.com first
                    return (
                        302,
                        {"location": "https://consent.google.com/ml?continue=" + urllib.parse.quote(url, safe="")},
                        _make_reader(""),
                        lambda: None,
                    )
                ds5 = _sample_ds5("Spotify", with_histogram=True)
                ds10 = [[_sample_gp_review("ssr-1", 4, "Good app")], [None, "tok_ssr"]]
                return 200, {}, _make_reader(_gp_html(ds5, ds10)), lambda: None

            if "consent.google.com" in url:
                parsed = urllib.parse.urlparse(url)
                cont = urllib.parse.parse_qs(parsed.query)["continue"][0]
                return 302, {"location": cont, "set-cookie": "consent_done=1; Path=/"}, _make_reader(""), lambda: None

            if "batchexecute" in url:
                qs = urllib.parse.parse_qs(body_s)
                freq = json.loads(qs["f.req"][0])
                inner = json.loads(freq[0][0][1])
                # Assert exact 1-null format: inner[0] is None and inner[1][2] is [count, None, token]
                assert inner[0] is None
                assert inner[1][2][1] is None
                star = inner[1][4][1]
                if star == 1:
                    return 200, {}, _make_reader(_ocpfdb_wire([_sample_gp_review("gp-star1", 1, "Crashes constantly")])), lambda: None
                if star == 2:
                    return 200, {}, _make_reader(_ocpfdb_wire([_sample_gp_review("gp-star2", 2, "Too many ads!")])), lambda: None
                return 200, {}, _make_reader(_ocpfdb_wire([_sample_gp_review("gp-newest", 5, "No crash, works great")])), lambda: None

            return 404, {}, _make_reader(""), lambda: None

        client = StoreHttpClient(rate_limiter=TokenBucketRateLimiter(max_rps=1000.0), transport=transport)

        # 404 returns app_not_found immediately WITHOUT calling batchexecute!
        res_404 = extract_google_play_app(client, "com.missing.app")
        self.assertEqual(res_404.status, "app_not_found")
        self.assertFalse(any("batchexecute" in u and "com.missing.app" in b for _, u, _, b in seen_requests))

        # Spotify flow: CONSENT cookie + consent.google.com redirect + ds:5/ds:10 + 3 oCPfdb POSTs (Newest, star1, star2)
        seen_requests.clear()
        res = extract_google_play_app(client, "com.spotify.music", max_reviews=20)
        self.assertEqual(res.status, "extracted")
        self.assertEqual(res.app_name, "Spotify")
        self.assertEqual(res.rating_histogram, {"1": 100, "2": 50, "3": 80, "4": 200, "5": 1000})
        self.assertTrue(any("consent.google.com" in u for _, u, _, _ in seen_requests))
        post_urls = [u for m, u, _, _ in seen_requests if m == "POST"]
        self.assertEqual(len(post_urls), 3)
        # Ensure PII removed in both review text/metadata and developer reply
        for r in res.reviews:
            self.assertNotIn("Private Reviewer Name", json.dumps(r))
            self.assertNotIn("999999999999", json.dumps(r))
            self.assertNotIn("dev@example.com", json.dumps(r))
            self.assertNotIn("415-555-0199", json.dumps(r))

    def test_google_play_circuit_breaker_when_both_layers_drift(self) -> None:
        def broken_transport(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
            if "details" in url:
                # HTML completely changed: no AF_initDataCallback ds:5/ds:10!
                return 200, {}, _make_reader("<html><body>New React App Shell</body></html>"), lambda: None
            if "batchexecute" in url:
                # RPC payload schema changed!
                return 200, {}, _make_reader(")]}'\n\n[[\"er\",\"UNKNOWN\",null]]"), lambda: None
            return 404, {}, _make_reader(""), lambda: None

        client = StoreHttpClient(rate_limiter=TokenBucketRateLimiter(max_rps=1000.0), transport=broken_transport)
        res = extract_google_play_app(client, "com.spotify.music")
        self.assertEqual(res.status, "upstream_schema_changed")
        self.assertEqual(res.error, "upstream_schema_changed")
        self.assertEqual(res.reviews, [])

    def test_google_play_sparse_app_with_null_ds5_51_is_not_circuit_breaker(self) -> None:
        def sparse_transport(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
            if "details" in url:
                ds5 = _sample_ds5("ZenNotes", with_histogram=False)
                ds10 = [[_sample_gp_review("zn-1", 4, "Works fine")], None]
                return 200, {}, _make_reader(_gp_html(ds5, ds10)), lambda: None
            if "batchexecute" in url:
                return 200, {}, _make_reader(_ocpfdb_wire([_sample_gp_review("zn-1", 4, "Works fine")])), lambda: None
            return 404, {}, _make_reader(""), lambda: None

        client = StoreHttpClient(rate_limiter=TokenBucketRateLimiter(max_rps=1000.0), transport=sparse_transport)
        res = extract_google_play_app(client, "md.zennotes")
        self.assertEqual(res.status, "extracted")
        self.assertEqual(len(res.reviews), 1)

    def test_token_bucket_strictly_at_most_1_5_rps_and_disallowed_redirect_blocked(self) -> None:
        now = [0.0]

        def fake_clock() -> float:
            return now[0]

        def fake_sleep(sec: float) -> None:
            now[0] += sec

        limiter = TokenBucketRateLimiter(max_rps=1.5, clock=fake_clock, sleeper=fake_sleep)
        timestamps: list[float] = []
        for _ in range(5):
            limiter.acquire("play.google.com")
            timestamps.append(now[0])

        # 5 requests at <=1.5 req/s: request 0 at 0s, requests 1..4 take >= 4 / 1.5 = 2.666s total!
        self.assertGreaterEqual(timestamps[-1] - timestamps[0], 4.0 / 1.5)
        for i in range(1, len(timestamps)):
            self.assertGreaterEqual(timestamps[i] - timestamps[i - 1], 1.0 / 1.5)

        def evil_redirect(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
            return 302, {"location": "https://evil.attacker.example/steal"}, _make_reader(""), lambda: None

        client = StoreHttpClient(rate_limiter=TokenBucketRateLimiter(max_rps=1000.0), transport=evil_redirect)
        with self.assertRaises(RedirectBlockedError):
            client.get("https://play.google.com/store/apps/details?id=com.spotify.music", follow_consent_redirects=True)

        # Verify 1-null payload helper structure
        form = build_ocpfdb_form_payload("com.spotify.music", sort=2, count=50, page_token="tok123", star_filter=1)
        freq = json.loads(form["f.req"])
        inner = json.loads(freq[0][0][1])
        self.assertIsNone(inner[0])
        self.assertEqual(inner[1][2], [50, None, "tok123"])
        self.assertEqual(inner[1][4][1], 1)


if __name__ == "__main__":
    unittest.main()
