#!/usr/bin/env python3
"""Regression tests for (1) Churn Radar sampling bias and (2) charge-before-deliver billing on the Standby MCP."""

from __future__ import annotations

import asyncio
from decimal import Decimal
import json
from pathlib import Path
import sys
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from typing import Any
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.google_play_adapter import extract_google_play_app  # noqa: E402
from src.http_client import StoreHttpClient, TokenBucketRateLimiter  # noqa: E402
from src.main import build_standby_http_server  # noqa: E402
from src.radar import AppExtractionResult, is_rating_unbiased_sample, synthesize_app_churn_radar  # noqa: E402
from src.security import AppTarget, normalize_app_target  # noqa: E402
from src.standby_billing import BillingError, StandbyBilling  # noqa: E402
from tests.test_adapters_mocked import _gp_html, _make_reader, _ocpfdb_wire, _sample_ds5, _sample_gp_review  # noqa: E402
from tests.test_billing_radar_and_diff import (  # noqa: E402
    _FakeChargeResult,
    _FakePricingInfo,
    _make_reviews_for_versions,
    _RealChargingActor,
)

SPOTIFY = {"name": "Spotify", "iosAppId": "324684580"}


# --------------------------------------------------------------------------------------------------------------------
# 1. Radar sampling bias
# --------------------------------------------------------------------------------------------------------------------
def _play_review(source: str, version: str, rating: int, idx: int) -> dict[str, Any]:
    return {
        "record_type": "review",
        "review_uid": f"android:com.x:{source}:{version}:{idx}",
        "platform": "android",
        "rating": rating,
        "app_version": version,
        "text": "crashes on launch" if rating <= 2 else "fine",
        "category": "crash_freeze" if rating <= 2 else "unclassified",
        "created_at": f"2026-12-10T00:{idx % 60:02d}:00Z",
        "source": source,
    }


def _newest_sample() -> list[dict[str, Any]]:
    """Unbiased Newest sample: current 3.0.0 is WORSE (avg 3.6) than previous 2.9.0 (avg 4.1)."""
    out: list[dict[str, Any]] = []
    # 3.0.0 -> 40 reviews: 8x1, 4x2, 6x3, 10x4, 12x5 -> avg 3.5 (here: computed below by the test, not hardcoded)
    for ver, dist in (("3.0.0", [1] * 8 + [2] * 4 + [3] * 6 + [4] * 10 + [5] * 12), ("2.9.0", [1] * 2 + [2] * 2 + [3] * 4 + [4] * 14 + [5] * 18)):
        for i, stars in enumerate(dist):
            out.append(_play_review("google_play_rpc:newest", ver, stars, i))
    return out


def _star_filtered(ver: str, n1: int, n2: int) -> list[dict[str, Any]]:
    out = [_play_review("google_play_rpc:star1", ver, 1, 1000 + i) for i in range(n1)]
    out += [_play_review("google_play_rpc:star2", ver, 2, 2000 + i) for i in range(n2)]
    return out


def _radar(reviews: list[dict[str, Any]], min_n: int = 30) -> dict[str, Any]:
    target = normalize_app_target({"name": "X", "googlePlayId": "com.x"})
    res = AppExtractionResult(target=target, status="extracted", app_name="X", reviews=reviews)
    return synthesize_app_churn_radar(res, min_sample_per_version=min_n)


class RadarSamplingBiasTests(unittest.TestCase):
    def test_source_classifier(self) -> None:
        self.assertTrue(is_rating_unbiased_sample({"source": "google_play_rpc:newest"}))
        self.assertTrue(is_rating_unbiased_sample({"source": "google_play_rpc:newest_p2"}))
        self.assertTrue(is_rating_unbiased_sample({"source": "google_play_ssr:ds10"}))
        self.assertTrue(is_rating_unbiased_sample({"source": "itunes_rss:us:p1"}))
        self.assertTrue(is_rating_unbiased_sample({}))
        self.assertFalse(is_rating_unbiased_sample({"source": "google_play_rpc:star1"}))
        self.assertFalse(is_rating_unbiased_sample({"source": "google_play_rpc:star2"}))

    def test_mixing_star_filtered_reviews_never_changes_ratings_or_regression(self) -> None:
        base = _radar(_newest_sample())
        self.assertEqual(base["radar_status"], "synthesized")
        cmp_base = base["comparisons"][0]
        self.assertEqual((cmp_base["current_version"], cmp_base["previous_version"]), ("3.0.0", "2.9.0"))
        self.assertLess(cmp_base["avg_rating_delta"], 0)
        self.assertTrue(base["regression_detected"], "the current version is genuinely worse in the Newest sample")

        # Reproduces the audited flip: different star-filtered shares per version (maxReviews=200 vs 400 style).
        for n1_cur, n2_cur, n1_prev, n2_prev in ((0, 0, 0, 0), (5, 2, 60, 30), (80, 20, 0, 0), (200, 100, 3, 1)):
            mixed = _newest_sample() + _star_filtered("3.0.0", n1_cur, n2_cur) + _star_filtered("2.9.0", n1_prev, n2_prev)
            out = _radar(mixed)
            c = out["comparisons"][0]
            for key in (
                "current_avg_rating",
                "previous_avg_rating",
                "avg_rating_delta",
                "current_low_star_rate",
                "previous_low_star_rate",
                "low_star_rate_delta",
                "current_sample_count",
                "previous_sample_count",
                "regression_detected",
            ):
                self.assertEqual(c[key], cmp_base[key], f"{key} changed when star-filtered reviews were mixed in")
            self.assertEqual(out["regression_detected"], base["regression_detected"])
            self.assertEqual(
                out["rating_sample"]["star_filtered_reviews_excluded"],
                n1_cur + n2_cur + n1_prev + n2_prev,
            )
            self.assertEqual(out["rating_sample"]["policy"], "unfiltered_recent_reviews_only")
            # Per-version stats must also ignore them.
            by_ver = {s["app_version"]: s for s in out["version_breakdown"]}
            self.assertEqual(by_ver["3.0.0"]["review_count"], cmp_base["current_sample_count"])

    def test_star_filtered_reviews_do_not_count_toward_min_sample(self) -> None:
        reviews = [_play_review("google_play_rpc:newest", "2.0", 3, i) for i in range(10)]
        reviews += [_play_review("google_play_rpc:newest", "1.0", 4, i) for i in range(10)]
        reviews += _star_filtered("2.0", 40, 20) + _star_filtered("1.0", 40, 20)
        out = _radar(reviews, min_n=30)
        self.assertEqual(out["radar_status"], "insufficient_sample")
        self.assertFalse(out["eligible_for_charge"], "no $0.01 charge when the unbiased sample is too small")

    def test_complaint_evidence_from_star_filtered_reviews_is_still_reported(self) -> None:
        out = _radar(_newest_sample() + _star_filtered("3.0.0", 10, 5))
        self.assertGreaterEqual(out["category_counts"]["crash_freeze"], 15)
        self.assertEqual(out["reviews_analyzed"], len(_newest_sample()) + 15)

    def test_google_play_adapter_prioritises_unfiltered_newest_over_star_filtered(self) -> None:
        """Star-filtered pages must neither starve the Newest sample nor survive a cap that Newest can fill."""

        def transport(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
            if "play.google.com/store/apps/details" in url:
                ds10 = [[_sample_gp_review("ssr-1", 4, "Good app")], [None, "tok_ssr"]]
                return 200, {}, _make_reader(_gp_html(_sample_ds5("X"), ds10)), lambda: None
            if "batchexecute" in url:
                qs = urllib.parse.parse_qs((body or b"").decode("utf-8"))
                inner = json.loads(json.loads(qs["f.req"][0])[0][0][1])
                star = inner[1][4][1]
                token = inner[1][2][2]
                if star == 1:
                    items = [_sample_gp_review(f"s1-{i}", 1, "Crashes constantly") for i in range(50)]
                    return 200, {}, _make_reader(_ocpfdb_wire(items)), lambda: None
                if star == 2:
                    items = [_sample_gp_review(f"s2-{i}", 2, "Too slow") for i in range(20)]
                    return 200, {}, _make_reader(_ocpfdb_wire(items)), lambda: None
                if token is None:
                    items = [_sample_gp_review(f"n1-{i}", 5, "Great") for i in range(60)]
                    return 200, {}, _make_reader(_ocpfdb_wire(items, next_tok="t2")), lambda: None
                items = [_sample_gp_review(f"n2-{i}", 4, "Nice") for i in range(60)]
                return 200, {}, _make_reader(_ocpfdb_wire(items)), lambda: None
            return 404, {}, _make_reader(""), lambda: None

        client = StoreHttpClient(rate_limiter=TokenBucketRateLimiter(max_rps=1000.0), transport=transport)
        res = extract_google_play_app(client, "com.x", max_reviews=100)
        self.assertEqual(len(res.reviews), 100)
        self.assertTrue(
            all(r["source"].startswith("google_play_rpc:newest") for r in res.reviews),
            "a cap that Newest can fill must contain zero star-filtered reviews",
        )

        # When the cap is larger than the Newest pool, star-filtered reviews follow (as complaint evidence).
        res_big = extract_google_play_app(client, "com.x", max_reviews=200)
        sources = [r["source"] for r in res_big.reviews]
        self.assertEqual(sum(s.startswith("google_play_rpc:newest") for s in sources), 120)
        self.assertEqual(sum(s.endswith("star1") for s in sources), 50)
        self.assertEqual(sum(s.endswith("star2") for s in sources), 20)
        first_filtered = min(i for i, s in enumerate(sources) if "star" in s)
        self.assertTrue(all("star" not in s for s in sources[:first_filtered]))


# --------------------------------------------------------------------------------------------------------------------
# 2. Standby billing
# --------------------------------------------------------------------------------------------------------------------
class _StandbyActor:
    """Fake Actor with an async charge() that records (event, count, request_id, idempotency_key)."""

    def __init__(
        self,
        *,
        is_ppe: bool = True,
        is_multi_tenant: bool = False,
        events: dict[str, Decimal] | None = None,
        charge_impl: Any = None,
    ) -> None:
        self.calls: list[tuple[str, int, str | None]] = []
        self.detailed_calls: list[tuple[str, int, str | None, str | None]] = []
        self._is_multi_tenant = is_multi_tenant
        self._pricing = _FakePricingInfo(
            "PAY_PER_EVENT" if is_ppe else "FREE",
            is_ppe,
            events if events is not None else {"review_extracted": Decimal("0.0001"), "app_radar_synthesized": Decimal("0.01")},
        )
        self._charge_impl = charge_impl
        self.log = MagicMock()

    def get_charging_manager(self) -> Any:
        pricing = self._pricing
        is_mt = self._is_multi_tenant

        class _CM:
            is_multi_tenant = is_mt

            def get_pricing_info(self_inner) -> Any:  # noqa: N805
                return pricing

        return _CM()

    async def charge(
        self,
        event_name: str,
        *,
        count: int = 1,
        request_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> Any:
        self.calls.append((event_name, count, request_id))
        self.detailed_calls.append((event_name, count, request_id, idempotency_key))
        if self._charge_impl is not None:
            return self._charge_impl(event_name, count)
        return _FakeChargeResult(charged_count=count)


class _LegacyStandbyActor(_StandbyActor):
    """Fake Actor whose charge() does NOT accept idempotency_key (tests _supports_kwarg guard)."""

    async def charge(self, event_name: str, *, count: int = 1, request_id: str | None = None) -> Any:  # type: ignore[override]
        self.calls.append((event_name, count, request_id))
        self.detailed_calls.append((event_name, count, request_id, None))
        if self._charge_impl is not None:
            return self._charge_impl(event_name, count)
        return _FakeChargeResult(charged_count=count)


class _ServerHarness:
    def __init__(self, actor: Any) -> None:
        self.loop = asyncio.new_event_loop()
        self._loop_thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self._loop_thread.start()
        if hasattr(actor, "__aenter__"):
            asyncio.run_coroutine_threadsafe(actor.__aenter__(), self.loop).result(10)
        self.actor = actor
        self.server = build_standby_http_server(actor, host="127.0.0.1", port=0, loop=self.loop)
        self.port = self.server.server_address[1]
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def call_extract(
        self,
        *,
        request_id: str | None,
        include_radar: bool = False,
        max_reviews: int = 100,
        apps: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        body = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "extract_app_reviews_and_churn_radar",
                "arguments": {
                    "apps": apps or [SPOTIFY],
                    "maxReviewsPerApp": max_reviews,
                    "includeChurnRadar": include_radar,
                    "minSamplePerVersion": 30,
                },
            },
        }
        headers = {"Content-Type": "application/json"}
        if request_id is not None:
            headers["X-Actor-Request-ID"] = request_id
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/mcp", data=json.dumps(body).encode("utf-8"), headers=headers, method="POST"
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            rpc = json.loads(resp.read().decode("utf-8"))
        text = rpc["result"]["content"][0]["text"]
        return {"is_error": rpc["result"]["isError"], "payload": json.loads(text), "raw": text}

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=5)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._loop_thread.join(timeout=5)


def _fake_extract(v_curr: tuple[str, int, int] = ("2.0", 30, 1), v_prev: tuple[str, int, int] = ("1.0", 30, 5)):
    calls: list[int] = []

    def _fn(client: Any, target: AppTarget, **kwargs: Any) -> AppExtractionResult:
        calls.append(1)
        return _make_reviews_for_versions(target, v_curr, v_prev)

    _fn.calls = calls  # type: ignore[attr-defined]
    return _fn


class StandbyBillingTests(unittest.TestCase):
    def _run(self, actor: Any, fake: Any, **call_kwargs: Any) -> tuple[dict[str, Any], _ServerHarness]:
        harness = _ServerHarness(actor)
        self.addCleanup(harness.close)
        with patch("src.mcp_server.extract_app_reviews", side_effect=fake):
            return harness.call_extract(**call_kwargs), harness

    def test_missing_request_id_is_refused_before_any_fetch_or_delivery(self) -> None:
        actor = _StandbyActor()
        fake = _fake_extract()
        out, _ = self._run(actor, fake, request_id=None)
        self.assertTrue(out["is_error"])
        self.assertEqual(out["payload"]["error"], "missing_request_id")
        self.assertEqual(actor.calls, [])
        self.assertEqual(fake.calls, [], "no upstream extraction may run without a chargeable request id")
        self.assertNotIn("review_uid", out["raw"])

    def test_reviews_and_radar_are_charged_with_request_id_then_delivered(self) -> None:
        actor = _StandbyActor()
        out, _ = self._run(actor, _fake_extract(), request_id="req-42", include_radar=True)
        self.assertFalse(out["is_error"])
        app = out["payload"]["apps"][0]
        self.assertEqual(len(app["reviews"]), 60)
        self.assertEqual(app["churn_radar"]["radar_status"], "synthesized")
        self.assertEqual(
            actor.calls,
            [("review_extracted", 60, "req-42"), ("app_radar_synthesized", 1, "req-42")],
        )
        self.assertEqual(
            actor.detailed_calls,
            [
                ("review_extracted", 60, "req-42", "req-42:review_extracted:1"),
                ("app_radar_synthesized", 1, "req-42", "req-42:app_radar_synthesized:2"),
            ],
        )
        self.assertFalse(out["payload"]["billing"]["charge_limit_reached"])

    def test_idempotency_key_increments_across_apps_in_session_and_skips_legacy_charge(self) -> None:
        actor = _StandbyActor()
        out, _ = self._run(
            actor,
            _fake_extract(),
            request_id="req-multi",
            include_radar=True,
            apps=[SPOTIFY, {"name": "Slack", "iosAppId": "618783545"}],
        )
        self.assertFalse(out["is_error"])
        self.assertEqual(
            actor.detailed_calls,
            [
                ("review_extracted", 60, "req-multi", "req-multi:review_extracted:1"),
                ("app_radar_synthesized", 1, "req-multi", "req-multi:app_radar_synthesized:2"),
                ("review_extracted", 60, "req-multi", "req-multi:review_extracted:3"),
                ("app_radar_synthesized", 1, "req-multi", "req-multi:app_radar_synthesized:4"),
            ],
        )

        # Legacy charge() without idempotency_key parameter must not receive idempotency_key kwarg.
        legacy = _LegacyStandbyActor()
        out_leg, _ = self._run(legacy, _fake_extract(), request_id="req-leg", include_radar=False)
        self.assertFalse(out_leg["is_error"])
        self.assertEqual(legacy.detailed_calls, [("review_extracted", 60, "req-leg", None)])

    def test_lock_is_not_held_across_actor_charge_network_call(self) -> None:
        actor = _StandbyActor(is_multi_tenant=True)
        harness = _ServerHarness(actor)
        self.addCleanup(harness.close)

        billing_obj = StandbyBilling(
            actor,
            harness.loop,
            required=True,
            configured_events={"review_extracted", "app_radar_synthesized"},
            event_prices={"review_extracted": Decimal("0.0001"), "app_radar_synthesized": Decimal("0.01")},
            max_total_charge_usd=None,
        )

        lock_free_observations: list[bool] = []
        in_flight: list[str] = []
        both_entered = asyncio.Event()

        async def overlapping_charge(
            event_name: str,
            *,
            count: int = 1,
            request_id: str | None = None,
            idempotency_key: str | None = None,
        ) -> Any:
            acquired = billing_obj._lock.acquire(blocking=False)
            if acquired:
                billing_obj._lock.release()
            lock_free_observations.append(acquired)
            in_flight.append(str(request_id))
            if len(in_flight) >= 2:
                both_entered.set()
            await asyncio.wait_for(both_entered.wait(), timeout=3.0)
            return _FakeChargeResult(charged_count=count)

        actor.charge = overlapping_charge  # type: ignore[method-assign]

        results: list[int] = []
        errors: list[BaseException] = []

        def worker(req_id: str) -> None:
            try:
                results.append(billing_obj.charge("review_extracted", 10, req_id))
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        t1 = threading.Thread(target=worker, args=("req-c1",))
        t2 = threading.Thread(target=worker, args=("req-c2",))
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)

        self.assertEqual(errors, [])
        self.assertEqual(results, [10, 10])
        self.assertEqual(lock_free_observations, [True, True])
        self.assertEqual(len(in_flight), 2)

    def test_single_tenant_reserved_budget_and_refund_on_partial_or_error(self) -> None:
        loop = asyncio.new_event_loop()
        lt = threading.Thread(target=loop.run_forever, daemon=True)
        lt.start()
        self.addCleanup(lambda: (loop.call_soon_threadsafe(loop.stop), lt.join(timeout=5)))

        entered = threading.Event()
        release = threading.Event()
        outcomes: list[Any] = [
            _FakeChargeResult(charged_count=1),  # first call reserves 4, confirms only 1 -> refunds 3!
            _FakeChargeResult(charged_count=1),
            RuntimeError("transient error"),  # refunds full reservation
            _FakeChargeResult(charged_count=4),
        ]

        def charge_impl(event: str, count: int) -> Any:
            if not entered.is_set():
                entered.set()
                release.wait(timeout=3.0)
            nxt = outcomes.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

        actor = _StandbyActor(charge_impl=charge_impl)
        billing = StandbyBilling(
            actor,
            loop,
            required=True,
            configured_events={"review_extracted", "app_radar_synthesized"},
            event_prices={"review_extracted": Decimal("0.0001"), "app_radar_synthesized": Decimal("0.01")},
            max_total_charge_usd=Decimal("0.0005"),  # max 5 reviews total
        )

        res1: list[int] = []
        t1 = threading.Thread(target=lambda: res1.append(billing.charge("review_extracted", 4, "req-1")))
        t1.start()
        self.assertTrue(entered.wait(timeout=2.0))
        # While t1 has 4 reserved ($0.0004), t2 asking for 4 can only reserve 1 ($0.0001)!
        res2 = billing.charge("review_extracted", 4, "req-2")
        self.assertEqual(res2, 1)
        release.set()
        t1.join(timeout=3.0)
        self.assertEqual(res1, [1])

        # Because t1 confirmed 1 and t2 confirmed 1 (spent=$0.0002), $0.0003 (3 reviews) remains;
        # next call fails -> refunds all reserved; final call can still charge up to 3.
        with self.assertRaises(BillingError):
            billing.charge("review_extracted", 2, "req-3")
        self.assertEqual(billing.charge("review_extracted", 5, "req-4"), 3)

    def test_multi_tenant_isolates_budget_across_request_ids_and_fails_closed(self) -> None:
        actor = _StandbyActor(is_multi_tenant=True)
        # Even if ACTOR_MAX_TOTAL_CHARGE_USD is tiny ($0.0002 = 2 reviews in single-tenant),
        # in MULTI_TENANT mode _spent/_max_total MUST NOT be shared across request_ids.
        with patch.dict("os.environ", {"ACTOR_MAX_TOTAL_CHARGE_USD": "0.0002"}):
            harness = _ServerHarness(actor)
            self.addCleanup(harness.close)
            with patch("src.mcp_server.extract_app_reviews", side_effect=_fake_extract()):
                out_a = harness.call_extract(request_id="tenant-a")
                out_b = harness.call_extract(request_id="tenant-b")
                out_missing = harness.call_extract(request_id=None)

        self.assertFalse(out_a["is_error"])
        self.assertFalse(out_b["is_error"])
        self.assertEqual(len(out_a["payload"]["apps"][0]["reviews"]), 60)
        self.assertEqual(len(out_b["payload"]["apps"][0]["reviews"]), 60)
        self.assertTrue(out_missing["is_error"])
        self.assertEqual(out_missing["payload"]["error"], "missing_request_id")

        # Direct MT checks: missing request_id, None charge result, and apify-* events all fail closed by exception.
        mt_none_actor = _StandbyActor(is_multi_tenant=True, charge_impl=lambda e, c: None)
        mt_billing = StandbyBilling(
            mt_none_actor,
            harness.loop,
            required=True,
            configured_events={"review_extracted", "app_radar_synthesized"},
            event_prices={"review_extracted": Decimal("0.0001"), "app_radar_synthesized": Decimal("0.01")},
            max_total_charge_usd=Decimal("0.0002"),
        )
        with self.assertRaises(BillingError) as ctx_id:
            mt_billing.charge("review_extracted", 1, "")
        self.assertEqual(ctx_id.exception.code, "missing_request_id")

        with self.assertRaises(BillingError) as ctx_none:
            mt_billing.charge("review_extracted", 1, "tenant-c")
        self.assertEqual(ctx_none.exception.code, "billing_failed")

        with self.assertRaises(BillingError) as ctx_apify:
            mt_billing.charge("apify-actor-start", 1, "tenant-c")
        self.assertEqual(ctx_apify.exception.code, "forbidden_event")
        self.assertEqual([c for c in mt_none_actor.calls if c[0].startswith("apify-")], [])

    def test_partial_charge_truncates_delivery_to_charged_count_and_withholds_radar(self) -> None:
        def impl(event: str, count: int) -> Any:
            return _FakeChargeResult(charged_count=min(count, 7), event_charge_limit_reached=True)

        actor = _StandbyActor(charge_impl=impl)
        out, _ = self._run(actor, _fake_extract(), request_id="req-1", include_radar=True)
        app = out["payload"]["apps"][0]
        self.assertEqual(len(app["reviews"]), 7)
        self.assertEqual(app["reviews_count"], 7)
        self.assertTrue(app["charge_limit_reached"])
        self.assertEqual(app["churn_radar"]["radar_status"], "charge_limit_reached")
        self.assertTrue(out["payload"]["billing"]["charge_limit_reached"])
        self.assertEqual([c[0] for c in actor.calls], ["review_extracted"], "radar must not be charged after a limit hit")

    def test_max_total_charge_budget_is_enforced_with_real_charging_manager(self) -> None:
        actor = _RealChargingActor(
            {},
            max_total_charge_usd=Decimal("0.0006"),
            events={"review_extracted": 0.0002, "app_radar_synthesized": 0.01},
        )
        # Real SDK charge() accepts request_id; adapt the test double signature.
        async def _charge(event_name: str, count: int = 1, request_id: str | None = None) -> Any:
            actor.charges.append((event_name, count))
            return await actor.manager.charge(event_name, count=count, request_id=request_id)

        actor.charge = _charge  # type: ignore[method-assign]
        out, _ = self._run(actor, _fake_extract(), request_id="req-9", include_radar=True)
        app = out["payload"]["apps"][0]
        self.assertEqual(len(app["reviews"]), 3, "$0.0006 budget / $0.0002 per review = exactly 3 deliverable reviews")
        self.assertEqual(actor.charges, [("review_extracted", 3)], "never ask the platform for more than the budget allows")
        self.assertEqual(app["churn_radar"]["radar_status"], "charge_limit_reached")

    def test_exhausted_budget_delivers_nothing_and_never_calls_charge(self) -> None:
        actor = _RealChargingActor(
            {},
            max_total_charge_usd=Decimal("0.0001"),  # cannot afford even one $0.0002 review
            events={"review_extracted": 0.0002, "app_radar_synthesized": 0.01},
        )
        out, _ = self._run(actor, _fake_extract(), request_id="req-0")
        self.assertEqual(out["payload"]["apps"][0]["reviews"], [])
        self.assertEqual(actor.charges, [])

    def test_charge_exception_is_surfaced_and_no_data_is_delivered(self) -> None:
        def boom(event: str, count: int) -> Any:
            raise RuntimeError("Apify API unreachable")

        actor = _StandbyActor(charge_impl=boom)
        out, _ = self._run(actor, _fake_extract(), request_id="req-err", include_radar=True)
        self.assertTrue(out["is_error"])
        self.assertEqual(out["payload"]["error"], "billing_error")
        app = out["payload"]["apps"][0]
        self.assertEqual(app["status"], "billing_error")
        self.assertEqual(app["error"], "billing_failed")
        self.assertEqual(app["reviews"], [])
        self.assertNotIn("review_uid", out["raw"], "unpaid review data must never leak into the response")

    def test_unreadable_charge_result_fails_closed(self) -> None:
        actor = _StandbyActor(charge_impl=lambda event, count: None)
        out, _ = self._run(actor, _fake_extract(), request_id="req-none")
        self.assertEqual(out["payload"]["apps"][0]["reviews"], [])

    def test_radar_charge_failure_withholds_radar_but_keeps_paid_reviews(self) -> None:
        def impl(event: str, count: int) -> Any:
            if event == "app_radar_synthesized":
                raise RuntimeError("radar charge failed")
            return _FakeChargeResult(charged_count=count)

        actor = _StandbyActor(charge_impl=impl)
        out, _ = self._run(actor, _fake_extract(), request_id="req-r", include_radar=True)
        app = out["payload"]["apps"][0]
        self.assertEqual(len(app["reviews"]), 60)
        self.assertEqual(app["churn_radar"]["radar_status"], "billing_error")
        self.assertNotIn("comparisons", app["churn_radar"])
        self.assertTrue(out["is_error"])

    def test_insufficient_sample_radar_is_never_charged(self) -> None:
        actor = _StandbyActor()
        out, _ = self._run(
            actor, _fake_extract(("2.0", 30, 1), ("1.0", 29, 5)), request_id="req-s", include_radar=True
        )
        self.assertEqual(out["payload"]["apps"][0]["churn_radar"]["radar_status"], "insufficient_sample")
        self.assertEqual([c[0] for c in actor.calls], ["review_extracted"])

    def test_non_ppe_run_is_free_and_does_not_require_request_id(self) -> None:
        actor = _StandbyActor(is_ppe=False)
        out, _ = self._run(actor, _fake_extract(), request_id=None)
        self.assertFalse(out["is_error"])
        self.assertEqual(len(out["payload"]["apps"][0]["reviews"]), 60)
        self.assertEqual(actor.calls, [])

    def test_metadata_tool_stays_free_and_needs_no_request_id(self) -> None:
        actor = _StandbyActor()
        harness = _ServerHarness(actor)
        self.addCleanup(harness.close)
        client_resp = None
        body = {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "inspect_app_store_metadata", "arguments": {"app": {"googlePlayId": "com.missing"}}},
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{harness.port}/mcp",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with patch("src.mcp_server.extract_app_reviews") as meta_fake:
            meta_fake.return_value = AppExtractionResult(
                target=normalize_app_target({"googlePlayId": "com.missing"}), status="app_not_found", app_name="x"
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                client_resp = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(client_resp["id"], 5)
        self.assertEqual(actor.calls, [])


if __name__ == "__main__":
    unittest.main()
