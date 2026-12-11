#!/usr/bin/env python3
"""iOS App Store Lookup + RSS Customer Reviews JSON adapter (max 10 pages, max 10 countries)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import time
from typing import Any

from .classifier import classify_review
from .http_client import StoreHttpClient, StoreHttpError
from .security import MAX_COUNTRIES, normalize_countries, scrub_pii_text, strip_author_pii

MAX_IOS_RSS_PAGES = 10
MAX_IOS_REVIEWS_PER_STOREFRONT = 500


@dataclass
class PlatformExtractionResult:
    """Normalized extraction payload for one platform (ios or android)."""

    platform: str
    target_id: str
    status: str  # "extracted" | "app_not_found" | "no_reviews" | "upstream_schema_changed" | "error"
    app_name: str = ""
    developer: str = ""
    current_version: str | None = None
    store_rating: float | None = None
    total_ratings: int | None = None
    total_reviews: int | None = None
    rating_histogram: dict[str, int] = field(default_factory=dict)
    reviews: list[dict[str, Any]] = field(default_factory=list)
    pages_fetched: int = 0
    countries_queried: list[str] = field(default_factory=list)
    deadline_reached: bool = False
    error: str | None = None
    metadata_source: str = ""


def _normalize_iso_timestamp(raw: str | None) -> str:
    if not raw or not isinstance(raw, str):
        return ""
    text = raw.strip()
    if not text:
        return ""
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    except ValueError:
        return text


def _normalize_rss_entries(raw_entry: Any) -> list[dict[str, Any]]:
    """Normalize iTunes RSS `feed.entry` across list, single dict, and None."""
    if raw_entry is None:
        return []
    if isinstance(raw_entry, dict):
        return [raw_entry]
    if isinstance(raw_entry, list):
        return [item for item in raw_entry if isinstance(item, dict)]
    return []


def _label(node: Any) -> str:
    if isinstance(node, dict):
        val = node.get("label")
        return str(val).strip() if val is not None else ""
    if isinstance(node, str):
        return node.strip()
    return ""


def _lookup_ios_app(
    client: StoreHttpClient,
    ios_app_id: str,
    countries: list[str],
) -> tuple[dict[str, Any] | None, str | None]:
    """Call itunes.apple.com/lookup; return (app_info, error_if_any)."""
    for country in countries[:MAX_COUNTRIES]:
        url = f"https://itunes.apple.com/lookup?id={ios_app_id}&country={country}"
        resp = client.get(url, accept_statuses=(404,))
        if resp.status == 404:
            continue
        try:
            payload = resp.json()
        except json.JSONDecodeError as exc:
            return None, f"invalid_lookup_json:{exc}"
        if not isinstance(payload, dict):
            return None, "invalid_lookup_payload"
        result_count = int(payload.get("resultCount") or 0)
        results = payload.get("results") or []
        if result_count > 0 and isinstance(results, list) and isinstance(results[0], dict):
            return results[0], None
    return None, None


def extract_ios_app(
    client: StoreHttpClient,
    ios_app_id: str,
    *,
    countries: list[str] | None = None,
    max_reviews: int = 20,
    metadata_only: bool = False,
    deadline: float | None = None,
) -> PlatformExtractionResult:
    """Extract iOS metadata via itunes.apple.com/lookup and reviews via RSS customerreviews JSON."""
    norm_countries = normalize_countries(countries)[:MAX_COUNTRIES]
    try:
        app_info, lookup_err = _lookup_ios_app(client, ios_app_id, norm_countries)
    except StoreHttpError as exc:
        return PlatformExtractionResult(
            platform="ios",
            target_id=ios_app_id,
            status="error",
            countries_queried=norm_countries,
            error=str(exc),
        )

    if lookup_err:
        return PlatformExtractionResult(
            platform="ios",
            target_id=ios_app_id,
            status="error",
            countries_queried=norm_countries,
            error=lookup_err,
        )

    if app_info is None:
        return PlatformExtractionResult(
            platform="ios",
            target_id=ios_app_id,
            status="app_not_found",
            countries_queried=norm_countries,
            error="app_not_found",
        )

    app_name = str(app_info.get("trackName") or "")
    developer = str(app_info.get("sellerName") or app_info.get("artistName") or "")
    current_version = str(app_info.get("version") or "").strip() or None
    raw_rating = app_info.get("averageUserRating")
    store_rating = round(float(raw_rating), 4) if isinstance(raw_rating, (int, float)) else None
    raw_count = app_info.get("userRatingCount")
    total_ratings = int(raw_count) if isinstance(raw_count, (int, float)) else None

    if metadata_only:
        return PlatformExtractionResult(
            platform="ios",
            target_id=ios_app_id,
            status="extracted",
            app_name=app_name,
            developer=developer,
            current_version=current_version,
            store_rating=store_rating,
            total_ratings=total_ratings,
            countries_queried=norm_countries,
            metadata_source="itunes_lookup",
        )

    reviews: list[dict[str, Any]] = []
    seen_review_uids: set[str] = set()
    pages_fetched = 0
    deadline_reached = False
    cap = max(1, min(int(max_reviews), MAX_IOS_REVIEWS_PER_STOREFRONT * len(norm_countries)))

    for country in norm_countries:
        if len(reviews) >= cap:
            break
        for page in range(1, MAX_IOS_RSS_PAGES + 1):
            if len(reviews) >= cap:
                break
            if deadline is not None and time.monotonic() >= deadline:
                deadline_reached = True
                break

            rss_url = (
                f"https://itunes.apple.com/{country}/rss/customerreviews/"
                f"page={page}/id={ios_app_id}/sortby=mostrecent/json"
            )
            try:
                resp = client.get(rss_url, accept_statuses=(400, 404))
            except StoreHttpError:
                break

            pages_fetched += 1
            # Apple returns HTTP 400 on page 11 or beyond available feed pages.
            if resp.status in (400, 404):
                break

            if not resp.body_text.strip():
                break

            try:
                feed_doc = resp.json()
            except json.JSONDecodeError:
                break

            if not isinstance(feed_doc, dict):
                break
            feed_obj = feed_doc.get("feed")
            if not isinstance(feed_obj, dict):
                break

            entries = _normalize_rss_entries(feed_obj.get("entry"))
            if not entries:
                break

            page_added = 0
            for entry in entries:
                # Skip app-metadata header entries that lack im:rating.
                if "im:rating" not in entry:
                    continue
                raw_rating_lbl = _label(entry.get("im:rating"))
                if not raw_rating_lbl.isdigit():
                    continue
                rating_val = int(raw_rating_lbl)
                if rating_val < 1 or rating_val > 5:
                    continue

                raw_rid = _label(entry.get("id"))
                if not raw_rid:
                    continue
                review_uid = f"ios:{ios_app_id}:{raw_rid}"
                if review_uid in seen_review_uids:
                    continue
                seen_review_uids.add(review_uid)

                title_clean = scrub_pii_text(_label(entry.get("title")))
                body_clean = scrub_pii_text(_label(entry.get("content")))
                combined_text = f"{title_clean} {body_clean}".strip()
                cls = classify_review(combined_text, rating=rating_val)

                app_ver = _label(entry.get("im:version")) or None
                created_iso = _normalize_iso_timestamp(_label(entry.get("updated")))
                vote_sum_raw = _label(entry.get("im:voteSum"))
                thumbs_up = int(vote_sum_raw) if vote_sum_raw.lstrip("-").isdigit() else 0

                item = strip_author_pii(
                    {
                        "record_type": "review",
                        "review_uid": review_uid,
                        "review_id": raw_rid,
                        "platform": "ios",
                        "app_id": ios_app_id,
                        "app_name": app_name,
                        "country": country,
                        "rating": rating_val,
                        "app_version": app_ver,
                        "title": title_clean,
                        "text": body_clean,
                        "created_at": created_iso,
                        "thumbs_up": thumbs_up,
                        "category": cls.category,
                        "categories": list(cls.categories),
                        "is_english": cls.is_english,
                        "source": f"itunes_rss:{country}:p{page}",
                    }
                )
                reviews.append(item)
                page_added += 1
                if len(reviews) >= cap:
                    break

            if page_added == 0 and len(entries) <= 1:
                break

        if deadline_reached:
            break

    status = "extracted" if reviews else "no_reviews"
    return PlatformExtractionResult(
        platform="ios",
        target_id=ios_app_id,
        status=status,
        app_name=app_name,
        developer=developer,
        current_version=current_version,
        store_rating=store_rating,
        total_ratings=total_ratings,
        reviews=reviews,
        pages_fetched=pages_fetched,
        countries_queried=norm_countries,
        deadline_reached=deadline_reached,
        metadata_source="itunes_lookup",
    )
