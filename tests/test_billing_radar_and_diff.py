#!/usr/bin/env python3
"""Tests for PPE billing invariants, ACTOR_MAX_TOTAL_CHARGE_USD, Churn Radar threshold, KV diffing, and Circuit Breaker."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from decimal import Decimal
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from apify import Configuration  # noqa: E402
from apify._charging import ChargingManagerImplementation  # noqa: E402
from src.ios_adapter import PlatformExtractionResult  # noqa: E402
from src.main import SNAPSHOT_KV_STORE_NAME, run_apify_actor  # noqa: E402
from src.radar import AppExtractionResult  # noqa: E402
from src.security import AppTarget  # noqa: E402


@dataclass(frozen=True)
class _FakeChargeResult:
    charged_count: int
    event_charge_limit_reached: bool = False


@dataclass
class _FakePricingInfo:
    pricing_model: str | None
    is_pay_per_event: bool
    per_event_prices: dict[str, Decimal]


class _FakeChargingManager:
    def __init__(self, pricing_info: _FakePricingInfo) -> None:
        self._pricing_info = pricing_info

    def get_pricing_info(self) -> _FakePricingInfo:
        return self._pricing_info


class _FakeKVS:
    def __init__(self) -> None:
        self.store: dict[str, object] = {}

    async def get_value(self, key: str) -> object | None:
        return self.store.get(key)

    async def set_value(self, key: str, value: object, content_type: str | None = None) -> None:
        self.store[key] = value


class _FakeActor:
    def __init__(
        self,
        actor_input: dict[str, object],
        *,
        pricing_info: _FakePricingInfo | None = None,
        shared_stores: dict[str, _FakeKVS] | None = None,
    ) -> None:
        self._input = actor_input
        self._pricing_info = pricing_info
        self.stores = shared_stores if shared_stores is not None else {}
        self.charges: list[tuple[str, int]] = []
        self.pushed: list[dict[str, object]] = []
        self.timeline: list[tuple[str, str]] = []
        self.log = MagicMock()
        self.exit_code = 0
        self.status_message: str | None = None

    async def __aenter__(self) -> _FakeActor:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        return None

    async def get_input(self) -> dict[str, object]:
        return self._input

    async def open_key_value_store(self, name: str = "default") -> _FakeKVS:
        if name not in self.stores:
            self.stores[name] = _FakeKVS()
        return self.stores[name]

    def get_charging_manager(self) -> _FakeChargingManager:
        if self._pricing_info is None:
            raise RuntimeError("No pricing configured")
        return _FakeChargingManager(self._pricing_info)

    async def charge(self, event_name: str, count: int = 1) -> object:
        self.charges.append((event_name, count))
        self.timeline.append(("charge", event_name))
        return _FakeChargeResult(charged_count=count, event_charge_limit_reached=False)

    async def push_data(self, item: dict[str, object]) -> None:
        self.pushed.append(item)
        self.timeline.append(("push_data", str(item.get("record_type", ""))))


class _RealChargingActor(_FakeActor):
    def __init__(
        self,
        actor_input: dict[str, object],
        *,
        max_total_charge_usd: Decimal,
        events: dict[str, float],
        shared_stores: dict[str, _FakeKVS] | None = None,
    ) -> None:
        super().__init__(actor_input, shared_stores=shared_stores)
        pricing = {
            "pricingModel": "PAY_PER_EVENT",
            "apifyMarginPercentage": 0.2,
            "createdAt": "2026-01-01T00:00:00Z",
            "startedAt": "2026-01-01T00:00:00Z",
            "pricingPerEvent": {
                "actorChargeEvents": {
                    name: {"eventTitle": name, "eventDescription": name, "eventPriceUsd": price}
                    for name, price in events.items()
                }
            },
        }
        config = Configuration(actor_pricing_info=pricing, max_total_charge_usd=max_total_charge_usd)
        config.charged_event_counts = {}
        self.manager = ChargingManagerImplementation(config, MagicMock())

    async def __aenter__(self) -> _RealChargingActor:
        await self.manager.__aenter__()
        return self

    def get_charging_manager(self) -> ChargingManagerImplementation:
        return self.manager

    async def charge(self, event_name: str, count: int = 1) -> object:
        self.charges.append((event_name, count))
        self.timeline.append(("charge", event_name))
        return await self.manager.charge(event_name, count=count)


def _make_reviews_for_versions(
    target: AppTarget,
    v_curr: tuple[str, int, int],
    v_prev: tuple[str, int, int],
    *,
    seen_ids: set[str] | None = None,
    only_new: bool = False,
    baseline: bool = False,
) -> AppExtractionResult:
    """Build deterministic review list for two versions: (ver_str, count, star_rating)."""
    all_revs: list[dict[str, object]] = []
    for ver, cnt, stars in (v_curr, v_prev):
        for i in range(cnt):
            uid = f"ios:{target.ios_app_id}:{ver}_{i}"
            all_revs.append(
                {
                    "record_type": "review",
                    "review_uid": uid,
                    "review_id": f"{ver}_{i}",
                    "platform": "ios",
                    "app_id": target.ios_app_id,
                    "app_name": target.name,
                    "country": "us",
                    "rating": stars,
                    "app_version": ver,
                    "title": "Feedback",
                    "text": "App crashes on launch" if stars <= 2 else "Works great",
                    "created_at": f"2026-12-10T00:{i % 60:02d}:00Z",
                    "thumbs_up": 0,
                    "category": "crash_freeze" if stars <= 2 else "unclassified",
                    "categories": ["crash_freeze"] if stars <= 2 else [],
                    "is_english": True,
                }
            )
    all_uids = [str(r["review_uid"]) for r in all_revs]
    if baseline:
        return AppExtractionResult(
            target=target,
            status="extracted",
            app_name=target.name,
            reviews=[],
            all_observed_review_uids=all_uids,
        )
    filtered = [r for r in all_revs if not only_new or r["review_uid"] not in (seen_ids or set())]
    status = "extracted" if filtered else ("no_new_reviews" if only_new and all_uids else "no_reviews")
    return AppExtractionResult(
        target=target,
        status=status,
        app_name=target.name,
        reviews=filtered,
        all_observed_review_uids=all_uids,
        ios_result=PlatformExtractionResult(platform="ios", target_id=target.ios_app_id or "", status="extracted"),
    )


class BillingRadarAndDiffTests(unittest.TestCase):
    def test_charge_before_push_and_max_total_charge_usd_respected(self) -> None:
        # Budget $0.0006 with review_extracted=$0.0002 & app_radar_synthesized=$0.01:
        # Allows 3 reviews ($0.0006), stops cleanly before 4th review AND before $0.01 radar!
        target_in = {"name": "Spotify", "iosAppId": "324684580"}
        actor = _RealChargingActor(
            {"apps": [target_in], "maxReviewsPerApp": 10, "includeChurnRadar": True, "minSamplePerVersion": 2},
            max_total_charge_usd=Decimal("0.0006"),
            events={"apify-actor-start": 0.00005, "review_extracted": 0.0002, "app_radar_synthesized": 0.01},
        )

        def fake_extract(client, target, **kwargs):
            return _make_reviews_for_versions(target, ("2.0", 2, 1), ("1.0", 2, 5))

        asyncio.run(run_apify_actor(actor=actor, extract_fn=fake_extract))

        self.assertEqual(len([x for x in actor.pushed if x["record_type"] == "review"]), 3)
        self.assertEqual(len([x for x in actor.pushed if x["record_type"] == "app_churn_radar"]), 0)
        self.assertEqual(
            actor.timeline,
            [
                ("charge", "review_extracted"),
                ("push_data", "review"),
                ("charge", "review_extracted"),
                ("push_data", "review"),
                ("charge", "review_extracted"),
                ("push_data", "review"),
            ],
        )
        self.assertNotIn("apify-actor-start", [ev for ev, _ in actor.charges])

        # Also test ACTOR_MAX_TOTAL_CHARGE_USD prevents overcharging $0.01 radar when remaining budget is $0.005!
        actor_radar_cap = _RealChargingActor(
            {"apps": [target_in], "maxReviewsPerApp": 20, "includeChurnRadar": True, "minSamplePerVersion": 2},
            max_total_charge_usd=Decimal("0.005"),
            events={"review_extracted": 0.0002, "app_radar_synthesized": 0.01},
        )
        asyncio.run(run_apify_actor(actor=actor_radar_cap, extract_fn=fake_extract))
        self.assertEqual(sum(1 for ev, _ in actor_radar_cap.charges if ev == "review_extracted"), 4)
        self.assertEqual(sum(1 for ev, _ in actor_radar_cap.charges if ev == "app_radar_synthesized"), 0)

        # Also verify explicit env ACTOR_MAX_TOTAL_CHARGE_USD is honored even on simple _FakeActor mock
        prev_env = os.environ.get("ACTOR_MAX_TOTAL_CHARGE_USD")
        try:
            os.environ["ACTOR_MAX_TOTAL_CHARGE_USD"] = "0.0004"
            actor_env = _FakeActor(
                {"apps": [target_in], "maxReviewsPerApp": 10},
                pricing_info=_FakePricingInfo("PAY_PER_EVENT", True, {"review_extracted": Decimal("0.0002")}),
            )
            asyncio.run(run_apify_actor(actor=actor_env, extract_fn=fake_extract))
            self.assertEqual(len(actor_env.charges), 2)
            self.assertEqual(len(actor_env.pushed), 2)
        finally:
            if prev_env is None:
                os.environ.pop("ACTOR_MAX_TOTAL_CHARGE_USD", None)
            else:
                os.environ["ACTOR_MAX_TOTAL_CHARGE_USD"] = prev_env

    def test_radar_min_sample_30_gate_insufficient_vs_synthesized(self) -> None:
        target_in = {"name": "Spotify", "iosAppId": "324684580"}
        pricing = _FakePricingInfo(
            "PAY_PER_EVENT",
            True,
            {"review_extracted": Decimal("0.0002"), "app_radar_synthesized": Decimal("0.01")},
        )

        # Below threshold: v2 has 30 reviews, v1 has 29 reviews (< 30!) -> insufficient_sample, NO radar charge!
        actor_low = _FakeActor(
            {"apps": [target_in], "maxReviewsPerApp": 100, "includeChurnRadar": True},
            pricing_info=pricing,
        )
        asyncio.run(
            run_apify_actor(
                actor=actor_low,
                extract_fn=lambda c, t, **kw: _make_reviews_for_versions(t, ("2.0", 30, 1), ("1.0", 29, 5)),
            )
        )
        self.assertEqual(sum(1 for ev, _ in actor_low.charges if ev == "review_extracted"), 59)
        self.assertEqual(sum(1 for ev, _ in actor_low.charges if ev == "app_radar_synthesized"), 0)
        summary_low = json.loads(str(actor_low.stores["default"].store["CHURN_RADAR_SUMMARY.json"]))
        self.assertEqual(summary_low["apps"][0]["radar_status"], "insufficient_sample")

        # Meets threshold: v2 has 30 reviews, v1 has 30 reviews -> synthesized & charged $0.01!
        actor_ok = _FakeActor(
            {"apps": [target_in], "maxReviewsPerApp": 100, "includeChurnRadar": True},
            pricing_info=pricing,
        )
        asyncio.run(
            run_apify_actor(
                actor=actor_ok,
                extract_fn=lambda c, t, **kw: _make_reviews_for_versions(t, ("2.0", 30, 1), ("1.0", 30, 5)),
            )
        )
        self.assertEqual(sum(1 for ev, _ in actor_ok.charges if ev == "review_extracted"), 60)
        self.assertEqual(sum(1 for ev, _ in actor_ok.charges if ev == "app_radar_synthesized"), 1)
        radars = [x for x in actor_ok.pushed if x["record_type"] == "app_churn_radar"]
        self.assertEqual(len(radars), 1)
        self.assertEqual(radars[0]["radar_status"], "synthesized")
        self.assertTrue(radars[0]["regression_detected"])
        self.assertEqual(radars[0]["comparisons"][0]["avg_rating_delta"], -4.0)

    def test_only_new_reviews_and_baseline_only_zero_charge_on_zero_new(self) -> None:
        stores: dict[str, _FakeKVS] = {}
        pricing = _FakePricingInfo(
            "PAY_PER_EVENT",
            True,
            {"review_extracted": Decimal("0.0002"), "app_radar_synthesized": Decimal("0.01")},
        )
        target_in = {"name": "Spotify", "iosAppId": "324684580"}

        # BaselineOnly -> 0 charges, 0 pushes, records all UIDs into app-churn-snapshots
        actor_base = _FakeActor(
            {"apps": [target_in], "baselineOnly": True, "includeChurnRadar": True},
            pricing_info=pricing,
            shared_stores=stores,
        )
        asyncio.run(
            run_apify_actor(
                actor=actor_base,
                extract_fn=lambda c, t, **kw: _make_reviews_for_versions(
                    t, ("2.0", 2, 2), ("1.0", 2, 5), baseline=kw["baseline"]
                ),
            )
        )
        self.assertEqual(actor_base.charges, [])
        self.assertEqual(actor_base.pushed, [])
        self.assertIn(SNAPSHOT_KV_STORE_NAME, stores)

        # Next run with onlyNewReviews=True and NO new reviews -> ZERO charges!
        actor_nonew = _FakeActor(
            {"apps": [target_in], "onlyNewReviews": True, "includeChurnRadar": True},
            pricing_info=pricing,
            shared_stores=stores,
        )
        asyncio.run(
            run_apify_actor(
                actor=actor_nonew,
                extract_fn=lambda c, t, **kw: _make_reviews_for_versions(
                    t,
                    ("2.0", 2, 2),
                    ("1.0", 2, 5),
                    seen_ids=kw["seen_review_uids"],
                    only_new=kw["only_new_reviews"],
                ),
            )
        )
        self.assertEqual(actor_nonew.charges, [])
        self.assertEqual(actor_nonew.pushed, [])

        # Run 3: 1 brand-new review added -> charges only 1 review_extracted!
        actor_one = _FakeActor(
            {"apps": [target_in], "onlyNewReviews": True},
            pricing_info=pricing,
            shared_stores=stores,
        )
        asyncio.run(
            run_apify_actor(
                actor=actor_one,
                extract_fn=lambda c, t, **kw: _make_reviews_for_versions(
                    t,
                    ("2.0", 3, 2),
                    ("1.0", 2, 5),
                    seen_ids=kw["seen_review_uids"],
                    only_new=kw["only_new_reviews"],
                ),
            )
        )
        self.assertEqual(actor_one.charges, [("review_extracted", 1)])
        self.assertEqual(len(actor_one.pushed), 1)

    def test_zero_charge_circuit_breaker_writes_zero_kv_and_zero_charges(self) -> None:
        pricing = _FakePricingInfo(
            "PAY_PER_EVENT",
            True,
            {"review_extracted": Decimal("0.0002"), "app_radar_synthesized": Decimal("0.01")},
        )
        actor = _FakeActor({"apps": [{"name": "BrokenGP", "googlePlayId": "com.broken.app"}]}, pricing_info=pricing)

        def broken_extract(client, target, **kwargs):
            return AppExtractionResult(
                target=target,
                status="upstream_schema_changed",
                app_name=target.display_name,
                error="upstream_schema_changed",
            )

        out = asyncio.run(run_apify_actor(actor=actor, extract_fn=broken_extract))
        self.assertEqual(out["status"], "upstream_schema_changed")
        self.assertEqual(out["error"], "upstream_schema_changed")
        self.assertEqual(actor.charges, [])
        self.assertEqual(actor.pushed, [])
        self.assertEqual(actor.stores, {}, "Zero-Charge Circuit Breaker must write ZERO KV stores")
        self.assertEqual(actor.exit_code, 1)

    def test_app_not_found_zero_charges_and_partial_only_new_never_loses_reviews(self) -> None:
        stores: dict[str, _FakeKVS] = {}
        pricing = _FakePricingInfo(
            "PAY_PER_EVENT",
            True,
            {"review_extracted": Decimal("0.0002"), "app_radar_synthesized": Decimal("0.01")},
        )
        actor_nf = _FakeActor(
            {"apps": [{"name": "Ghost", "iosAppId": "999999999"}], "onlyNewReviews": True},
            pricing_info=pricing,
            shared_stores=stores,
        )
        asyncio.run(
            run_apify_actor(
                actor=actor_nf,
                extract_fn=lambda c, t, **kw: AppExtractionResult(
                    target=t, status="app_not_found", app_name=t.display_name, error="app_not_found"
                ),
            )
        )
        self.assertEqual(actor_nf.charges, [])
        self.assertEqual(actor_nf.pushed, [])
        self.assertEqual(stores[SNAPSHOT_KV_STORE_NAME].store, {})

        # Partial onlyNewReviews: 4 available, maxReviewsPerApp=2 -> Run 1 gets 2, Run 2 gets remaining 2!
        target_in = {"name": "Spotify", "iosAppId": "324684580"}
        part_stores: dict[str, _FakeKVS] = {}

        def _extract_capped(client, target, **kw):
            full = _make_reviews_for_versions(
                target,
                ("2.0", 2, 1),
                ("1.0", 2, 5),
                seen_ids=kw["seen_review_uids"],
                only_new=kw["only_new_reviews"],
            )
            full.reviews = full.reviews[: kw["max_reviews_per_app"]]
            return full

        a1 = _FakeActor(
            {"apps": [target_in], "maxReviewsPerApp": 2, "onlyNewReviews": True},
            pricing_info=pricing,
            shared_stores=part_stores,
        )
        asyncio.run(run_apify_actor(actor=a1, extract_fn=_extract_capped))
        self.assertEqual(len(a1.pushed), 2)
        self.assertEqual(len(a1.charges), 2)

        a2 = _FakeActor(
            {"apps": [target_in], "maxReviewsPerApp": 10, "onlyNewReviews": True},
            pricing_info=pricing,
            shared_stores=part_stores,
        )
        asyncio.run(run_apify_actor(actor=a2, extract_fn=_extract_capped))
        self.assertEqual(len(a2.pushed), 2)
        self.assertEqual(len(a2.charges), 2)
        all_uids = {r["review_uid"] for r in a1.pushed + a2.pushed}
        self.assertEqual(len(all_uids), 4)


if __name__ == "__main__":
    unittest.main()
