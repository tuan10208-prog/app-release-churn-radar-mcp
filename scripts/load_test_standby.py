#!/usr/bin/env python3
"""Local 8-way concurrent Standby MCP load test (mocked upstream, >=500 reviews/call, psutil peak RSS)."""

from __future__ import annotations

import asyncio
from decimal import Decimal
import gc
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any
import urllib.parse
import urllib.request

import psutil

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.http_client import StoreHttpClient, TokenBucketRateLimiter  # noqa: E402
from src.main import _TenancyProbe, build_standby_http_server  # noqa: E402

LOAD_TEST_OUTPUT = ROOT / "LOAD_TEST_RSS.json"
STANDBY_POLICY_PATH = ROOT / ".actor" / "standby_policy.json"


def _make_reader(text: str):
    data = text.encode("utf-8")
    pos = [0]

    def read_fn(n: int) -> bytes:
        out = data[pos[0] : pos[0] + n]
        pos[0] += len(out)
        return out

    return read_fn


def _build_fixture_client() -> StoreHttpClient:
    """Offline mocked upstream serving >=300 iOS + >=300 Google Play reviews per app (600 total >= 500)."""
    lookup_body = json.dumps(
        {
            "resultCount": 1,
            "results": [
                {
                    "trackName": "Spotify",
                    "version": "9.2.6",
                    "averageUserRating": 4.7,
                    "userRatingCount": 43000000,
                }
            ],
        }
    )

    def ios_page_body(page: int) -> str:
        entries = []
        for idx in range(50):
            global_idx = (page - 1) * 50 + idx
            ver = "9.2.6" if global_idx < 150 else "9.2.4"
            rating = "1" if global_idx < 100 else "5"
            text = (
                "App crashes on launch after update; login failed with error."
                if rating == "1"
                else "Works smoothly every day, no crash at all."
            )
            entries.append(
                {
                    "im:rating": {"label": rating},
                    "im:version": {"label": ver},
                    "id": {"label": f"ios-{page}-{idx}"},
                    "title": {"label": "Review"},
                    "content": {"label": text},
                    "updated": {"label": f"2026-12-10T{(global_idx % 24):02d}:{(global_idx % 60):02d}:00Z"},
                }
            )
        return json.dumps({"feed": {"entry": entries}})

    def gp_ds5() -> list[Any]:
        block: list[Any] = [None] * 70
        block[0] = ["Spotify"]
        block[68] = ["Spotify AB"]
        block[51] = [
            ["4.3", 4.3],
            [None, ["100", 100], ["50", 50], ["80", 80], ["200", 200], ["1000", 1000]],
            ["1430", 1430],
            ["500", 500],
        ]
        return [[[]], [None, None, block]]

    def gp_review_tuple(rid: str, rating: int, text: str, version: str, ts: int) -> list[Any]:
        return [rid, ["Anon", [None, 2]], rating, None, text, [ts, 0], 1, None, None, ["0", "Anon"], version]

    gp_html_body = (
        "<html><body><script>AF_initDataCallback({key: 'ds:5', hash: '1', data:"
        + json.dumps(gp_ds5())
        + ", sideChannel: {}});</script>"
        "<script>AF_initDataCallback({key: 'ds:10', hash: '2', data:"
        + json.dumps([[gp_review_tuple("gp-ssr-1", 4, "Good audio", "9.2.6", 1796800000)], [None, None]])
        + ", sideChannel: {}});</script></body></html>"
    )

    def ocpfdb_body(star: int | None, token: str | None) -> str:
        items = []
        if star is None:
            offset = 0 if token is None else int(token.split("-")[1])
            for idx in range(100):
                g = offset + idx
                ver = "9.2.6" if g < 150 else "9.2.4"
                rating = 2 if g < 80 else 5
                txt = "Battery drain and lag after latest release." if rating <= 2 else "Great playlists."
                items.append(gp_review_tuple(f"gp-n-{g}", rating, txt, ver, 1796800000 - g))
            next_tok = f"p-{offset + 100}" if offset + 100 < 300 else None
        else:
            for idx in range(25):
                items.append(gp_review_tuple(f"gp-s{star}-{idx}", star, "Paywall keeps locking features.", "9.2.6", 1796700000 - idx))
            next_tok = None
        inner = json.dumps([items, [None, next_tok] if next_tok else None])
        outer = json.dumps([["wrb.fr", "oCPfdb", inner, None, None, None, "generic"]])
        return ")]}'\n\n" + str(len(outer)) + "\n" + outer

    def transport(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
        if "itunes.apple.com/lookup" in url:
            return 200, {}, _make_reader(lookup_body), lambda: None
        if "itunes.apple.com" in url and "rss/customerreviews" in url:
            for p in range(1, 7):
                if f"/page={p}/" in url:
                    return 200, {}, _make_reader(ios_page_body(p)), lambda: None
            return 400, {}, _make_reader(""), lambda: None
        if "play.google.com/store/apps/details" in url:
            return 200, {}, _make_reader(gp_html_body), lambda: None
        if "batchexecute" in url:
            qs = urllib.parse.parse_qs((body or b"").decode("utf-8"))
            inner = json.loads(json.loads(qs["f.req"][0])[0][0][1])
            star = inner[1][4][1]
            tok = inner[1][2][2]
            return 200, {}, _make_reader(ocpfdb_body(star, tok)), lambda: None
        return 404, {}, _make_reader(""), lambda: None

    return StoreHttpClient(rate_limiter=TokenBucketRateLimiter(max_rps=10_000.0), transport=transport)


class _LoadActor:
    def get_charging_manager(self) -> Any:
        class _Info:
            is_pay_per_event = True
            per_event_prices = {
                "review_extracted": Decimal("0.0001"),
                "app_radar_synthesized": Decimal("0.01"),
            }
            max_total_charge_usd = None

        class _CM:
            is_multi_tenant = True

            def get_pricing_info(self) -> Any:
                return _Info()

        return _CM()

    async def charge(
        self,
        event_name: str,
        *,
        count: int = 1,
        request_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        return {"charged_count": count, "event_charge_limit_reached": False}


def run_load_test(*, concurrency: int = 8, max_reviews_per_app: int = 600) -> dict[str, Any]:
    proc = psutil.Process(os.getpid())
    gc.collect()
    baseline_rss = proc.memory_info().rss

    loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()

    client = _build_fixture_client()
    server = build_standby_http_server(
        _LoadActor(),
        host="127.0.0.1",
        port=0,
        client=client,
        loop=loop,
        tenancy_probe=_TenancyProbe(lambda: "MULTI_TENANT_load"),
    )
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    peak_rss = [baseline_rss]
    stop_sampling = threading.Event()

    def sampler() -> None:
        while not stop_sampling.is_set():
            rss = proc.memory_info().rss
            if rss > peak_rss[0]:
                peak_rss[0] = rss
            time.sleep(0.005)

    sampler_thread = threading.Thread(target=sampler, daemon=True)
    sampler_thread.start()

    results: list[dict[str, Any]] = []
    errors: list[str] = []
    res_lock = threading.Lock()
    start_barrier = threading.Barrier(concurrency, timeout=10.0)

    def worker(idx: int) -> None:
        payload = {
            "jsonrpc": "2.0",
            "id": idx + 1,
            "method": "tools/call",
            "params": {
                "name": "extract_app_reviews_and_churn_radar",
                "arguments": {
                    "apps": [{"name": "Spotify", "iosAppId": "324684580", "googlePlayId": "com.spotify.music"}],
                    "countries": ["us"],
                    "maxReviewsPerApp": max_reviews_per_app,
                    "includeChurnRadar": True,
                    "minSamplePerVersion": 30,
                },
            },
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/mcp",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Actor-Request-ID": f"load-req-{idx}"},
            method="POST",
        )
        start_barrier.wait()
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                doc = json.loads(resp.read().decode("utf-8"))
            res_obj = doc["result"]
            inner = json.loads(res_obj["content"][0]["text"])
            cnt = sum(int(a.get("reviews_count") or 0) for a in inner["apps"])
            with res_lock:
                results.append(
                    {
                        "worker": idx,
                        "http_status": resp.status,
                        "is_error": bool(res_obj.get("isError")),
                        "reviews_count": cnt,
                    }
                )
        except Exception as exc:  # noqa: BLE001
            with res_lock:
                errors.append(f"worker-{idx}: {type(exc).__name__}: {exc}")

    t0 = time.monotonic()
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    elapsed_secs = round(time.monotonic() - t0, 3)

    stop_sampling.set()
    sampler_thread.join(timeout=2)
    server.shutdown()
    server.server_close()
    srv_thread.join(timeout=5)
    loop.call_soon_threadsafe(loop.stop)
    loop_thread.join(timeout=5)

    gc.collect()
    post_gc_rss = proc.memory_info().rss

    mib = 1024 * 1024
    baseline_mb = round(baseline_rss / mib, 2)
    peak_mb = round(peak_rss[0] / mib, 2)
    post_gc_mb = round(post_gc_rss / mib, 2)
    exceeds_180 = peak_mb > 180.0

    report = {
        "concurrent_calls": concurrency,
        "max_reviews_per_app": max_reviews_per_app,
        "min_reviews_per_call": min((r["reviews_count"] for r in results), default=0),
        "total_reviews_delivered": sum(r["reviews_count"] for r in results),
        "all_succeeded": (len(errors) == 0 and len(results) == concurrency and all(not r["is_error"] for r in results)),
        "errors": errors,
        "elapsed_secs": elapsed_secs,
        "baseline_rss_bytes": baseline_rss,
        "baseline_rss_mb": baseline_mb,
        "peak_rss_bytes": peak_rss[0],
        "peak_rss_mb": peak_mb,
        "post_gc_rss_mb": post_gc_mb,
        "rss_limit_mb": 180.0,
        "peak_exceeds_180mb": exceeds_180,
        "recommended_standby_policy": (
            {"desiredRequestsPerActorRun": 2, "maxRequestsPerActorRun": 4}
            if exceeds_180
            else {"desiredRequestsPerActorRun": 4, "maxRequestsPerActorRun": 8}
        ),
        "workers": sorted(results, key=lambda x: x["worker"]),
    }

    if exceeds_180 and STANDBY_POLICY_PATH.is_file():
        pol = json.loads(STANDBY_POLICY_PATH.read_text(encoding="utf-8"))
        pol["desiredRequestsPerActorRun"] = 2
        pol["maxRequestsPerActorRun"] = 4
        STANDBY_POLICY_PATH.write_text(json.dumps(pol, indent=2) + "\n", encoding="utf-8")

    LOAD_TEST_OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    out = run_load_test()
    print(json.dumps(out, indent=2))
    raise SystemExit(0 if out["all_succeeded"] and out["min_reviews_per_call"] >= 500 else 1)
