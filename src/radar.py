#!/usr/bin/env python3
"""Dual-store app review orchestration, deterministic version-comparison Churn Radar, and KV report builders."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import re
from typing import Any

from .classifier import CATEGORIES, UNCLASSIFIED
from .google_play_adapter import extract_google_play_app
from .http_client import StoreHttpClient
from .ios_adapter import PlatformExtractionResult, extract_ios_app
from .security import (
    AppTarget,
    DEFAULT_MAX_REVIEWS_PER_APP,
    DEFAULT_MIN_SAMPLE_PER_VERSION,
    MAX_REVIEWS_PER_APP_CAP,
    coerce_bounded_int,
    normalize_app_target,
    normalize_countries,
    strip_author_pii,
)


@dataclass
class AppExtractionResult:
    """Combined iOS + Google Play extraction result for a single target app."""

    target: AppTarget
    status: str  # "extracted" | "app_not_found" | "no_reviews" | "no_new_reviews" | "upstream_schema_changed" | "error"
    app_name: str
    reviews: list[dict[str, Any]] = field(default_factory=list)
    all_observed_review_uids: list[str] = field(default_factory=list)
    ios_result: PlatformExtractionResult | None = None
    google_play_result: PlatformExtractionResult | None = None
    classified_ratio: float = 0.0
    deadline_reached: bool = False
    error: str | None = None


# Reviews fetched with a server-side star filter (oCPfdb star=1 / star=2) over-represent low ratings by construction.
# They are still delivered (and classified) as complaint evidence, but they must NEVER enter rating statistics
# (avg_rating / low_star_rate) because the filtered share differs between versions -> pure sampling noise.
RATING_BIASED_SOURCE_PREFIXES: tuple[str, ...] = ("google_play_rpc:star",)
RADAR_SAMPLE_POLICY = "unfiltered_recent_reviews_only"


def is_rating_unbiased_sample(review: dict[str, Any]) -> bool:
    """True when the review came from an unfiltered recency-ordered feed (iOS mostrecent, Play Newest / SSR)."""
    source = str(review.get("source") or "")
    return not source.startswith(RATING_BIASED_SOURCE_PREFIXES)


def _version_sort_key(version_str: str, latest_ts: str) -> tuple[tuple[int, ...], str, str]:
    nums = tuple(int(x) for x in re.findall(r"\d+", version_str))
    return (nums, latest_ts, version_str)


def _compute_classified_ratio(reviews: list[dict[str, Any]]) -> float:
    if not reviews:
        return 0.0
    classified = sum(1 for r in reviews if r.get("category") and r.get("category") != UNCLASSIFIED)
    return round(classified / len(reviews), 4)


def _category_counts(reviews: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {cat: 0 for cat in CATEGORIES}
    counts[UNCLASSIFIED] = 0
    for rev in reviews:
        cat = str(rev.get("category") or UNCLASSIFIED)
        if cat in counts:
            counts[cat] += 1
        else:
            counts[UNCLASSIFIED] += 1
    return counts


def _balance_dual_store_reviews(
    ios_reviews: list[dict[str, Any]],
    gp_reviews: list[dict[str, Any]],
    *,
    max_reviews: int,
    has_ios: bool,
    has_gp: bool,
) -> list[dict[str, Any]]:
    if not has_ios:
        return list(gp_reviews[:max_reviews])
    if not has_gp:
        return list(ios_reviews[:max_reviews])

    ios_quota = (max_reviews + 1) // 2
    gp_quota = max_reviews - ios_quota

    taken_ios = ios_reviews[:ios_quota]
    taken_gp = gp_reviews[:gp_quota]

    remaining = max_reviews - (len(taken_ios) + len(taken_gp))
    if remaining > 0 and len(ios_reviews) > len(taken_ios):
        extra_ios = ios_reviews[len(taken_ios) : len(taken_ios) + remaining]
        taken_ios = taken_ios + extra_ios
        remaining -= len(extra_ios)
    if remaining > 0 and len(gp_reviews) > len(taken_gp):
        extra_gp = gp_reviews[len(taken_gp) : len(taken_gp) + remaining]
        taken_gp = taken_gp + extra_gp

    combined = taken_ios + taken_gp
    combined.sort(key=lambda r: str(r.get("created_at") or ""), reverse=True)
    return combined[:max_reviews]


def extract_app_reviews(
    client: StoreHttpClient,
    raw_app: Any,
    *,
    countries: list[str] | None = None,
    max_reviews_per_app: int = DEFAULT_MAX_REVIEWS_PER_APP,
    only_new_reviews: bool = False,
    seen_review_uids: set[str] | None = None,
    baseline: bool = False,
    metadata_only: bool = False,
    deadline: float | None = None,
) -> AppExtractionResult:
    """Extract normalized, PII-scrubbed reviews across iOS and/or Google Play for one app."""
    target = normalize_app_target(raw_app)
    eff_countries = list(target.countries) if target.countries else normalize_countries(countries)
    cap = coerce_bounded_int(
        max_reviews_per_app,
        default=DEFAULT_MAX_REVIEWS_PER_APP,
        minimum=1,
        maximum=MAX_REVIEWS_PER_APP_CAP,
        name="maxReviewsPerApp",
    )
    seen = seen_review_uids or set()

    # When onlyNewReviews=True, fetch extra headroom before filtering seen IDs so new items aren't masked.
    fetch_cap = min(500, max(cap * 3, 60)) if (only_new_reviews or baseline) else cap

    ios_res: PlatformExtractionResult | None = None
    gp_res: PlatformExtractionResult | None = None

    if target.ios_app_id:
        ios_res = extract_ios_app(
            client,
            target.ios_app_id,
            countries=eff_countries,
            max_reviews=fetch_cap,
            metadata_only=metadata_only,
            deadline=deadline,
        )

    if target.google_play_id:
        gp_gl = eff_countries[0] if eff_countries else "us"
        gp_res = extract_google_play_app(
            client,
            target.google_play_id,
            gl=gp_gl,
            hl="en",
            max_reviews=fetch_cap,
            metadata_only=metadata_only,
            deadline=deadline,
        )

    # Zero-Charge Circuit Breaker: if Google Play tripped upstream_schema_changed, abort safely!
    if gp_res is not None and gp_res.status == "upstream_schema_changed":
        return AppExtractionResult(
            target=target,
            status="upstream_schema_changed",
            app_name=target.display_name,
            ios_result=ios_res,
            google_play_result=gp_res,
            deadline_reached=bool((ios_res and ios_res.deadline_reached) or gp_res.deadline_reached),
            error="upstream_schema_changed",
        )

    platform_results = [r for r in (ios_res, gp_res) if r is not None]
    if platform_results and all(r.status == "app_not_found" for r in platform_results):
        return AppExtractionResult(
            target=target,
            status="app_not_found",
            app_name=target.display_name,
            ios_result=ios_res,
            google_play_result=gp_res,
            error="app_not_found",
        )

    if platform_results and all(r.status == "error" for r in platform_results):
        errs = "; ".join(f"{r.platform}:{r.error}" for r in platform_results if r.error)
        return AppExtractionResult(
            target=target,
            status="error",
            app_name=target.display_name,
            ios_result=ios_res,
            google_play_result=gp_res,
            error=errs or "extraction_error",
        )

    app_name = (
        (ios_res.app_name if ios_res and ios_res.app_name else "")
        or (gp_res.app_name if gp_res and gp_res.app_name else "")
        or target.display_name
    )

    ios_all = list(ios_res.reviews) if ios_res else []
    gp_all = list(gp_res.reviews) if gp_res else []

    all_observed_uids: list[str] = []
    seen_obs: set[str] = set()
    for rev in ios_all + gp_all:
        uid = str(rev.get("review_uid") or "")
        if uid and uid not in seen_obs:
            seen_obs.add(uid)
            all_observed_uids.append(uid)

    if baseline:
        return AppExtractionResult(
            target=target,
            status="extracted" if all_observed_uids else "no_reviews",
            app_name=app_name,
            reviews=[],
            all_observed_review_uids=all_observed_uids,
            ios_result=ios_res,
            google_play_result=gp_res,
            classified_ratio=_compute_classified_ratio(ios_all + gp_all),
            deadline_reached=any(r.deadline_reached for r in platform_results),
        )

    if only_new_reviews:
        ios_filtered = [r for r in ios_all if r.get("review_uid") not in seen]
        gp_filtered = [r for r in gp_all if r.get("review_uid") not in seen]
    else:
        ios_filtered = ios_all
        gp_filtered = gp_all

    merged_reviews = _balance_dual_store_reviews(
        ios_filtered,
        gp_filtered,
        max_reviews=cap,
        has_ios=bool(target.ios_app_id and ios_res and ios_res.status != "app_not_found"),
        has_gp=bool(target.google_play_id and gp_res and gp_res.status != "app_not_found"),
    )
    merged_reviews = [strip_author_pii(r) for r in merged_reviews]

    if metadata_only:
        status = "extracted"
    elif merged_reviews:
        status = "extracted"
    elif only_new_reviews and all_observed_uids:
        status = "no_new_reviews"
    else:
        status = "no_reviews"

    return AppExtractionResult(
        target=target,
        status=status,
        app_name=app_name,
        reviews=merged_reviews,
        all_observed_review_uids=all_observed_uids,
        ios_result=ios_res,
        google_play_result=gp_res,
        classified_ratio=_compute_classified_ratio(merged_reviews),
        deadline_reached=any(r.deadline_reached for r in platform_results),
    )


def synthesize_app_churn_radar(
    app_res: AppExtractionResult,
    *,
    reviews_override: list[dict[str, Any]] | None = None,
    min_sample_per_version: int = DEFAULT_MIN_SAMPLE_PER_VERSION,
) -> dict[str, Any]:
    """Compare average rating across app_version buckets; returns 'synthesized' ONLY when each compared version >= min_sample_per_version."""
    min_n = coerce_bounded_int(
        min_sample_per_version,
        default=DEFAULT_MIN_SAMPLE_PER_VERSION,
        minimum=1,
        maximum=500,
        name="minSamplePerVersion",
    )
    reviews = list(reviews_override if reviews_override is not None else app_res.reviews)
    overall_classified_ratio = _compute_classified_ratio(reviews)
    overall_cat_counts = _category_counts(reviews)

    # Rating statistics use ONLY the unbiased (unfiltered, recency-ordered) sample; see RATING_BIASED_SOURCE_PREFIXES.
    sample_reviews = [r for r in reviews if is_rating_unbiased_sample(r)]
    excluded_star_filtered = len(reviews) - len(sample_reviews)

    # Group sampled reviews with non-empty app_version by (platform, app_version).
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    missing_version_count = 0
    for rev in sample_reviews:
        ver = str(rev.get("app_version") or "").strip()
        plat = str(rev.get("platform") or "unknown").strip().lower()
        if not ver:
            missing_version_count += 1
            continue
        buckets.setdefault((plat, ver), []).append(rev)

    version_stats_by_platform: dict[str, list[dict[str, Any]]] = {}
    for (plat, ver), grp in buckets.items():
        n = len(grp)
        avg_rating = round(sum(int(r.get("rating") or 0) for r in grp) / n, 4)
        low_star = sum(1 for r in grp if int(r.get("rating") or 0) <= 2)
        low_rate = round(low_star / n, 4)
        latest_ts = max(str(r.get("created_at") or "") for r in grp)
        earliest_ts = min(str(r.get("created_at") or "") for r in grp)
        stat = {
            "platform": plat,
            "app_version": ver,
            "review_count": n,
            "meets_min_sample": n >= min_n,
            "avg_rating": avg_rating,
            "low_star_count": low_star,
            "low_star_rate": low_rate,
            "classified_ratio": _compute_classified_ratio(grp),
            "category_counts": _category_counts(grp),
            "earliest_review_at": earliest_ts,
            "latest_review_at": latest_ts,
        }
        version_stats_by_platform.setdefault(plat, []).append(stat)

    comparisons: list[dict[str, Any]] = []
    for plat, stats_list in sorted(version_stats_by_platform.items()):
        stats_list.sort(key=lambda s: _version_sort_key(s["app_version"], s["latest_review_at"]), reverse=True)
        qualifying = [s for s in stats_list if s["review_count"] >= min_n]
        if len(qualifying) >= 2:
            curr = qualifying[0]
            prev = qualifying[1]
            avg_delta = round(curr["avg_rating"] - prev["avg_rating"], 4)
            low_delta = round(curr["low_star_rate"] - prev["low_star_rate"], 4)
            cat_deltas = {
                cat: curr["category_counts"][cat] - prev["category_counts"][cat]
                for cat in CATEGORIES
                if curr["category_counts"][cat] > 0 or prev["category_counts"][cat] > 0
            }
            top_regressing = sorted(
                ((cat, delta) for cat, delta in cat_deltas.items() if delta > 0),
                key=lambda item: (-item[1], item[0]),
            )
            regression_detected = avg_delta <= -0.25 or low_delta >= 0.10
            comparisons.append(
                {
                    "platform": plat,
                    "current_version": curr["app_version"],
                    "previous_version": prev["app_version"],
                    "current_sample_count": curr["review_count"],
                    "previous_sample_count": prev["review_count"],
                    "current_avg_rating": curr["avg_rating"],
                    "previous_avg_rating": prev["avg_rating"],
                    "avg_rating_delta": avg_delta,
                    "current_low_star_rate": curr["low_star_rate"],
                    "previous_low_star_rate": prev["low_star_rate"],
                    "low_star_rate_delta": low_delta,
                    "regression_detected": regression_detected,
                    "top_regressing_categories": [
                        {"category": cat, "delta_count": delta} for cat, delta in top_regressing
                    ],
                }
            )

    radar_status = "synthesized" if comparisons else "insufficient_sample"
    all_versions_flat = [s for lst in version_stats_by_platform.values() for s in lst]

    store_meta: dict[str, Any] = {}
    if app_res.ios_result is not None:
        store_meta["ios"] = {
            "app_id": app_res.ios_result.target_id,
            "status": app_res.ios_result.status,
            "current_version": app_res.ios_result.current_version,
            "store_rating": app_res.ios_result.store_rating,
            "total_ratings": app_res.ios_result.total_ratings,
        }
    if app_res.google_play_result is not None:
        store_meta["android"] = {
            "package_id": app_res.google_play_result.target_id,
            "status": app_res.google_play_result.status,
            "store_rating": app_res.google_play_result.store_rating,
            "total_ratings": app_res.google_play_result.total_ratings,
            "total_reviews": app_res.google_play_result.total_reviews,
            "rating_histogram": app_res.google_play_result.rating_histogram,
        }

    return {
        "record_type": "app_churn_radar",
        "radar_status": radar_status,
        "eligible_for_charge": radar_status == "synthesized",
        "app_key": app_res.target.canonical_key,
        "app_name": app_res.app_name,
        "ios_app_id": app_res.target.ios_app_id,
        "google_play_id": app_res.target.google_play_id,
        "min_sample_per_version": min_n,
        "reviews_analyzed": len(reviews),
        "rating_sample": {
            "policy": RADAR_SAMPLE_POLICY,
            "reviews_in_rating_sample": len(sample_reviews),
            "star_filtered_reviews_excluded": excluded_star_filtered,
        },
        "reviews_without_version": missing_version_count,
        "classified_ratio": overall_classified_ratio,
        "category_counts": overall_cat_counts,
        "versions_observed": len(all_versions_flat),
        "version_breakdown": all_versions_flat,
        "comparisons": comparisons,
        "regression_detected": any(c["regression_detected"] for c in comparisons),
        "store_metadata": store_meta,
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }


def build_kv_churn_radar_summary_json(
    app_summaries: list[dict[str, Any]],
    pushed_radars: list[dict[str, Any]],
    *,
    monitor_key: str,
) -> str:
    payload = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "monitor_key": monitor_key,
        "apps_count": len(app_summaries),
        "synthesized_radars_count": len(pushed_radars),
        "apps": app_summaries,
        "radars": pushed_radars,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def build_kv_churn_radar_report_md(
    app_summaries: list[dict[str, Any]],
    pushed_reviews: list[dict[str, Any]],
    *,
    monitor_key: str,
) -> str:
    lines = [
        "# App Release-Regression & Churn Radar Report",
        "",
        f"- **Monitor Key:** `{monitor_key}`",
        f"- **Apps Processed:** `{len(app_summaries)}`",
        f"- **Total Reviews Pushed:** `{len(pushed_reviews)}`",
        "",
        "## Per-App Summary",
        "",
        "| App | Status | Reviews | Classified Ratio | Radar Status | Regression |",
        "|---|---|---:|---:|---|---|",
    ]
    for app in app_summaries:
        lines.append(
            f"| {app.get('app_name', '-')} | `{app.get('status', '-')}` | "
            f"{app.get('reviews_pushed', 0)} | {app.get('classified_ratio', 0.0):.2%} | "
            f"`{app.get('radar_status', 'skipped')}` | `{app.get('regression_detected', False)}` |"
        )
    lines.append("")
    return "\n".join(lines)
