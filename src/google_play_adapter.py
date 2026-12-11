#!/usr/bin/env python3
"""Google Play adapter: GET details HTML (AF_initDataCallback ds:5 & ds:10) + batchexecute oCPfdb (1-null) + Circuit Breaker."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import re
import time
from typing import Any

from .classifier import classify_review
from .http_client import DEFAULT_GOOGLE_CONSENT_COOKIES, StoreHttpClient, StoreHttpError
from .ios_adapter import PlatformExtractionResult
from .security import scrub_pii_text, strip_author_pii

MAX_GP_REVIEWS_PER_STOREFRONT = 500
_AF_CALLBACK_START_RE = re.compile(r"AF_initDataCallback\(\{\s*key:\s*['\"](ds:\d+)['\"]")
_DATA_FIELD_RE = re.compile(r"data\s*:\s*")


def extract_af_init_data_callbacks(html: str) -> dict[str, Any]:
    """Safely extract AF_initDataCallback payloads using json.JSONDecoder.raw_decode."""
    decoder = json.JSONDecoder()
    results: dict[str, Any] = {}
    if not html:
        return results

    for match in _AF_CALLBACK_START_RE.finditer(html):
        key = match.group(1)
        search_window = html[match.end() : match.end() + 400]
        data_match = _DATA_FIELD_RE.search(search_window)
        if not data_match:
            continue
        json_start = match.end() + data_match.end()
        try:
            parsed_val, _ = decoder.raw_decode(html, json_start)
            results[key] = parsed_val
        except json.JSONDecodeError:
            continue
    return results


def parse_ds5_metadata(ds5: Any) -> tuple[bool, dict[str, Any]]:
    """Validate and extract metadata + 1-to-5 star histogram from AF_initDataCallback ds:5.

    Returns (schema_valid, metadata_dict). Note: ds5[1][2][51] may be None on apps with very few ratings.
    """
    if not isinstance(ds5, list) or len(ds5) < 2 or not isinstance(ds5[1], list) or len(ds5[1]) < 3:
        return False, {}
    block = ds5[1][2]
    if not isinstance(block, list) or not block:
        return False, {}
    title_node = block[0]
    if not isinstance(title_node, list) or not title_node or not isinstance(title_node[0], str) or not title_node[0].strip():
        return False, {}

    title = title_node[0].strip()
    developer = ""
    for dev_idx in (68, 37):
        if len(block) > dev_idx and isinstance(block[dev_idx], list) and block[dev_idx]:
            if isinstance(block[dev_idx][0], str) and block[dev_idx][0].strip():
                developer = block[dev_idx][0].strip()
                break

    store_rating: float | None = None
    total_ratings: int | None = None
    total_reviews: int | None = None
    histogram: dict[str, int] = {}

    if len(block) > 51 and block[51] is not None:
        r_block = block[51]
        if not isinstance(r_block, list) or len(r_block) < 2:
            return False, {}
        if isinstance(r_block[0], list) and len(r_block[0]) >= 2 and isinstance(r_block[0][1], (int, float)):
            store_rating = round(float(r_block[0][1]), 4)
        hist_arr = r_block[1] if len(r_block) > 1 and isinstance(r_block[1], list) else None
        if hist_arr and len(hist_arr) >= 6:
            for star in range(1, 6):
                entry = hist_arr[star]
                if isinstance(entry, list) and len(entry) >= 2 and isinstance(entry[1], (int, float)):
                    histogram[str(star)] = int(entry[1])
        if len(r_block) > 2 and isinstance(r_block[2], list) and len(r_block[2]) >= 2 and isinstance(r_block[2][1], (int, float)):
            total_ratings = int(r_block[2][1])
        if len(r_block) > 3 and isinstance(r_block[3], list) and len(r_block[3]) >= 2 and isinstance(r_block[3][1], (int, float)):
            total_reviews = int(r_block[3][1])

    return True, {
        "title": title,
        "developer": developer,
        "store_rating": store_rating,
        "total_ratings": total_ratings,
        "total_reviews": total_reviews,
        "rating_histogram": histogram,
    }


def _parse_review_tuple(
    raw_item: Any,
    *,
    package_id: str,
    app_name: str,
    country: str,
    source_tag: str,
) -> tuple[bool, dict[str, Any] | None]:
    """Validate and normalize one Google Play review tuple (from ds:10 or oCPfdb).

    Returns (tuple_schema_valid, normalized_review_dict_or_none).
    Strictly drops author identity (item[1], item[9], item[7][0]) and scrubs PII in text/reply.
    """
    if not isinstance(raw_item, list) or len(raw_item) < 6:
        return False, None
    review_id = raw_item[0]
    rating_raw = raw_item[2]
    text_raw = raw_item[4]
    ts_node = raw_item[5]

    if not isinstance(review_id, str) or not review_id.strip():
        return False, None
    if isinstance(rating_raw, bool) or not isinstance(rating_raw, int) or not (1 <= rating_raw <= 5):
        return False, None
    if text_raw is not None and not isinstance(text_raw, str):
        return False, None
    if not isinstance(ts_node, list) or not ts_node or not isinstance(ts_node[0], (int, float)):
        return False, None

    ts_sec = float(ts_node[0])
    try:
        created_iso = datetime.fromtimestamp(ts_sec, tz=timezone.utc).isoformat().replace("+00:00", "Z")
    except (OverflowError, OSError, ValueError):
        created_iso = ""

    thumbs_up = int(raw_item[6]) if len(raw_item) > 6 and isinstance(raw_item[6], (int, float)) else 0

    app_version: str | None = None
    if len(raw_item) > 10 and isinstance(raw_item[10], str) and raw_item[10].strip():
        app_version = raw_item[10].strip()

    reply_text: str | None = None
    reply_at: str | None = None
    if len(raw_item) > 7 and isinstance(raw_item[7], list) and len(raw_item[7]) >= 2:
        if isinstance(raw_item[7][1], str) and raw_item[7][1].strip():
            reply_text = scrub_pii_text(raw_item[7][1].strip())
        if len(raw_item[7]) >= 3 and isinstance(raw_item[7][2], list) and raw_item[7][2]:
            if isinstance(raw_item[7][2][0], (int, float)):
                try:
                    reply_at = (
                        datetime.fromtimestamp(float(raw_item[7][2][0]), tz=timezone.utc)
                        .isoformat()
                        .replace("+00:00", "Z")
                    )
                except (OverflowError, OSError, ValueError):
                    reply_at = None

    clean_text = scrub_pii_text((text_raw or "").strip())
    cls = classify_review(clean_text, rating=rating_raw)

    record: dict[str, Any] = {
        "record_type": "review",
        "review_uid": f"android:{package_id}:{review_id.strip()}",
        "review_id": review_id.strip(),
        "platform": "android",
        "app_id": package_id,
        "app_name": app_name,
        "country": country,
        "rating": rating_raw,
        "app_version": app_version,
        "title": "",
        "text": clean_text,
        "created_at": created_iso,
        "thumbs_up": thumbs_up,
        "category": cls.category,
        "categories": list(cls.categories),
        "is_english": cls.is_english,
        "source": source_tag,
    }
    if reply_text:
        record["developer_reply_text"] = reply_text
    if reply_at:
        record["developer_reply_at"] = reply_at

    return True, strip_author_pii(record)


def parse_ds10_reviews(
    ds10: Any,
    *,
    package_id: str,
    app_name: str,
    country: str,
) -> tuple[bool, list[dict[str, Any]], str | None]:
    """Validate and parse SSR reviews from AF_initDataCallback ds:10."""
    if ds10 is None:
        return True, [], None
    if not isinstance(ds10, list):
        return False, [], None
    if not ds10 or ds10[0] is None:
        return True, [], None
    if not isinstance(ds10[0], list):
        return False, [], None

    parsed_reviews: list[dict[str, Any]] = []
    for raw_item in ds10[0]:
        ok, rev = _parse_review_tuple(
            raw_item,
            package_id=package_id,
            app_name=app_name,
            country=country,
            source_tag="google_play_ssr:ds10",
        )
        if not ok:
            return False, [], None
        if rev is not None:
            parsed_reviews.append(rev)

    next_token: str | None = None
    if len(ds10) > 1 and isinstance(ds10[1], list) and len(ds10[1]) > 1 and isinstance(ds10[1][1], str):
        next_token = ds10[1][1]
    return True, parsed_reviews, next_token


def build_ocpfdb_form_payload(
    package_id: str,
    *,
    sort: int = 2,
    count: int = 50,
    page_token: str | None = None,
    star_filter: int | None = None,
) -> dict[str, str]:
    """Build 1-null format batchexecute oCPfdb form payload."""
    filter_arr = [None, star_filter, None, None, None, None, None, None, 1]
    inner = json.dumps(
        [None, [2, sort, [count, None, page_token], None, filter_arr], [package_id, 7]],
        separators=(",", ":"),
    )
    freq = json.dumps([[["oCPfdb", inner, None, "generic"]]], separators=(",", ":"))
    return {"f.req": freq}


def parse_ocpfdb_response(
    raw_body: str,
    *,
    package_id: str,
    app_name: str,
    country: str,
    source_tag: str,
) -> tuple[bool, list[dict[str, Any]], str | None]:
    """Parse Google Play batchexecute oCPfdb response envelope and review tuples."""
    if not raw_body or not raw_body.strip():
        return False, [], None

    outer: Any = None
    for line in raw_body.splitlines():
        s = line.strip()
        if s.startswith("[["):
            try:
                cand = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(cand, list):
                outer = cand
                break

    if not isinstance(outer, list):
        return False, [], None

    rpc_row: list[Any] | None = None
    for row in outer:
        if isinstance(row, list) and len(row) >= 3 and row[0] == "wrb.fr" and row[1] == "oCPfdb":
            rpc_row = row
            break

    if rpc_row is None:
        return False, [], None

    inner_raw = rpc_row[2]
    if inner_raw is None:
        # Valid RPC response with empty payload (no reviews for filter/page)
        return True, [], None
    if not isinstance(inner_raw, str):
        return False, [], None

    try:
        inner = json.loads(inner_raw)
    except json.JSONDecodeError:
        return False, [], None

    if not isinstance(inner, list) or not inner:
        return False, [], None
    if inner[0] is None:
        return True, [], None
    if not isinstance(inner[0], list):
        return False, [], None

    reviews: list[dict[str, Any]] = []
    for raw_item in inner[0]:
        ok, rev = _parse_review_tuple(
            raw_item,
            package_id=package_id,
            app_name=app_name,
            country=country,
            source_tag=source_tag,
        )
        if not ok:
            return False, [], None
        if rev is not None:
            reviews.append(rev)

    next_token: str | None = None
    if len(inner) > 1 and isinstance(inner[1], list) and len(inner[1]) > 1 and isinstance(inner[1][1], str):
        next_token = inner[1][1]

    return True, reviews, next_token


def extract_google_play_app(
    client: StoreHttpClient,
    package_id: str,
    *,
    gl: str = "us",
    hl: str = "en",
    max_reviews: int = 20,
    metadata_only: bool = False,
    deadline: float | None = None,
) -> PlatformExtractionResult:
    """Extract Google Play app metadata & reviews (details GET + oCPfdb Newest/star1/star2 + Circuit Breaker)."""
    details_url = f"https://play.google.com/store/apps/details?id={package_id}&hl={hl}&gl={gl}"
    try:
        details_resp = client.get(
            details_url,
            headers={"Accept-Language": "en-US,en;q=0.9"},
            cookies=dict(DEFAULT_GOOGLE_CONSENT_COOKIES),
            follow_consent_redirects=True,
            accept_statuses=(404,),
        )
    except StoreHttpError as exc:
        return PlatformExtractionResult(
            platform="android",
            target_id=package_id,
            status="error",
            countries_queried=[gl],
            error=str(exc),
        )

    if details_resp.status == 404:
        return PlatformExtractionResult(
            platform="android",
            target_id=package_id,
            status="app_not_found",
            countries_queried=[gl],
            error="app_not_found",
        )

    callbacks = extract_af_init_data_callbacks(details_resp.body_text)
    ds5_ok, meta = parse_ds5_metadata(callbacks.get("ds:5"))
    app_name = meta.get("title") or package_id
    ds10_ok, ssr_reviews, _ = parse_ds10_reviews(
        callbacks.get("ds:10"),
        package_id=package_id,
        app_name=app_name,
        country=gl,
    )
    layer1_valid = ds5_ok and ds10_ok

    if metadata_only:
        if not ds5_ok:
            return PlatformExtractionResult(
                platform="android",
                target_id=package_id,
                status="upstream_schema_changed",
                countries_queried=[gl],
                error="upstream_schema_changed",
            )
        return PlatformExtractionResult(
            platform="android",
            target_id=package_id,
            status="extracted",
            app_name=app_name,
            developer=meta.get("developer") or "",
            store_rating=meta.get("store_rating"),
            total_ratings=meta.get("total_ratings"),
            total_reviews=meta.get("total_reviews"),
            rating_histogram=meta.get("rating_histogram") or {},
            countries_queried=[gl],
            metadata_source="google_play_ds5",
        )

    cap = max(1, min(int(max_reviews), MAX_GP_REVIEWS_PER_STOREFRONT))
    batch_size = min(max(cap, 50), 100)
    rpc_url = f"https://play.google.com/_/PlayStoreUi/data/batchexecute?rpcids=oCPfdb&hl={hl}&gl={gl}"

    layer2_valid = False
    newest_reviews: list[dict[str, Any]] = []
    star1_reviews: list[dict[str, Any]] = []
    star2_reviews: list[dict[str, Any]] = []
    pages_fetched = 1  # details page GET
    deadline_reached = False

    def _run_ocpfdb_post(
        *,
        star_filter: int | None,
        page_token: str | None,
        source_tag: str,
    ) -> tuple[bool, list[dict[str, Any]], str | None]:
        nonlocal pages_fetched
        form = build_ocpfdb_form_payload(
            package_id,
            sort=2,
            count=batch_size,
            page_token=page_token,
            star_filter=star_filter,
        )
        try:
            resp = client.post_form(
                rpc_url,
                form,
                cookies=dict(DEFAULT_GOOGLE_CONSENT_COOKIES),
                accept_statuses=(400, 404),
            )
        except StoreHttpError:
            return False, [], None
        pages_fetched += 1
        if resp.status >= 400:
            return False, [], None
        return parse_ocpfdb_response(
            resp.body_text,
            package_id=package_id,
            app_name=app_name,
            country=gl,
            source_tag=source_tag,
        )

    # Plan per War Room Spec: 1 POST Newest + 2 POST star=1 and star=2 (token bucket <= 1.5 req/s).
    ok_n, revs_n, next_tok_n = _run_ocpfdb_post(star_filter=None, page_token=None, source_tag="google_play_rpc:newest")
    if ok_n:
        layer2_valid = True
        newest_reviews.extend(revs_n)

    if deadline is None or time.monotonic() < deadline:
        ok_1, revs_1, _ = _run_ocpfdb_post(star_filter=1, page_token=None, source_tag="google_play_rpc:star1")
        if ok_1:
            layer2_valid = True
            star1_reviews.extend(revs_1)
    else:
        deadline_reached = True

    if not deadline_reached and (deadline is None or time.monotonic() < deadline):
        ok_2, revs_2, _ = _run_ocpfdb_post(star_filter=2, page_token=None, source_tag="google_play_rpc:star2")
        if ok_2:
            layer2_valid = True
            star2_reviews.extend(revs_2)
    else:
        deadline_reached = True

    # Zero-Charge Circuit Breaker: if BOTH Layer 1 (ds:5/ds:10) AND Layer 2 (oCPfdb) failed schema validation -> abort!
    if not layer1_valid and not layer2_valid:
        return PlatformExtractionResult(
            platform="android",
            target_id=package_id,
            status="upstream_schema_changed",
            countries_queried=[gl],
            pages_fetched=pages_fetched,
            deadline_reached=deadline_reached,
            error="upstream_schema_changed",
        )

    # Optional extra Newest pagination. Only the unfiltered Newest feed counts toward `cap` here: star-filtered
    # reviews are complaint evidence, not a rating sample, so they must not starve the unbiased Newest sample the
    # Churn Radar depends on.
    seen_ids: set[str] = {r["review_uid"] for r in (newest_reviews + ssr_reviews)}
    tok = next_tok_n
    extra_pages = 0
    while ok_n and tok and len(seen_ids) < cap and extra_pages < 4:
        if deadline is not None and time.monotonic() >= deadline:
            deadline_reached = True
            break
        ok_more, revs_more, next_tok_more = _run_ocpfdb_post(
            star_filter=None,
            page_token=tok,
            source_tag=f"google_play_rpc:newest_p{extra_pages + 2}",
        )
        if not ok_more or not revs_more:
            break
        newest_reviews.extend(revs_more)
        for r in revs_more:
            seen_ids.add(r["review_uid"])
        if next_tok_more == tok:
            break
        tok = next_tok_more
        extra_pages += 1

    # Merge unique reviews in priority order: Newest -> SSR ds:10 -> star=1 -> star=2 (unbiased sample first, so a
    # maxReviews cap truncates the star-filtered complaint evidence before it truncates the rating sample).
    merged: list[dict[str, Any]] = []
    emitted_uids: set[str] = set()
    for bucket in (newest_reviews, ssr_reviews, star1_reviews, star2_reviews):
        for rev in bucket:
            uid = rev["review_uid"]
            if uid in emitted_uids:
                continue
            emitted_uids.add(uid)
            merged.append(rev)
            if len(merged) >= cap:
                break
        if len(merged) >= cap:
            break

    status = "extracted" if merged else "no_reviews"
    return PlatformExtractionResult(
        platform="android",
        target_id=package_id,
        status=status,
        app_name=app_name,
        developer=meta.get("developer") or "",
        store_rating=meta.get("store_rating"),
        total_ratings=meta.get("total_ratings"),
        total_reviews=meta.get("total_reviews"),
        rating_histogram=meta.get("rating_histogram") or {},
        reviews=merged,
        pages_fetched=pages_fetched,
        countries_queried=[gl],
        deadline_reached=deadline_reached,
        metadata_source="google_play_ds5" if ds5_ok else "google_play_rpc",
    )
