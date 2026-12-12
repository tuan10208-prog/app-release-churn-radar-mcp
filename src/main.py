#!/usr/bin/env python3
"""Apify PPE Actor, Apify Standby Streamable HTTP MCP Server, and Local 0-credit CLI Entrypoint."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Callable, Iterable, Mapping
from decimal import Decimal, InvalidOperation
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import signal
import sys
import threading
import time
from typing import Any
import urllib.parse
import urllib.request

from .http_client import StoreHttpClient
from .mcp_server import _text_result as _mcp_text_result
from .mcp_server import handle_mcp_request
from .radar import (
    AppExtractionResult,
    build_kv_churn_radar_report_md,
    build_kv_churn_radar_summary_json,
    extract_app_reviews,
    synthesize_app_churn_radar,
)
from .standby_billing import StandbyBilling, _supports_kwarg
from .security import (
    AppTarget,
    DEFAULT_MAX_REVIEWS_PER_APP,
    DEFAULT_MIN_SAMPLE_PER_VERSION,
    MAX_REVIEWS_PER_APP_CAP,
    coerce_bounded_int,
    normalize_app_target,
    normalize_countries,
)

SNAPSHOT_KV_STORE_NAME = "app-churn-snapshots"
MAX_SEEN_IDS_STORED = 10_000
MAX_HTTP_BODY_BYTES = 1 * 1024 * 1024
DEFAULT_EXAMPLE_APP = {
    "name": "Spotify",
    "iosAppId": "324684580",
    "googlePlayId": "com.spotify.music",
}


def _safe_kv_key(monitor_key: str, app_key: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{monitor_key}__{app_key}")
    return clean[:120]


def _normalize_apps_input(raw_apps: Any) -> list[AppTarget]:
    items = raw_apps if isinstance(raw_apps, list) and raw_apps else [DEFAULT_EXAMPLE_APP]
    deduped: list[AppTarget] = []
    seen_keys: set[str] = set()
    for raw in items:
        target = normalize_app_target(raw)
        if target.canonical_key not in seen_keys:
            seen_keys.add(target.canonical_key)
            deduped.append(target)
    return deduped


def _snapshot_seen_list(prev_snap: Any) -> list[str]:
    if not isinstance(prev_snap, Mapping):
        return []
    raw = prev_snap.get("seen_review_uids")
    if not isinstance(raw, list):
        return []
    return [str(x) for x in raw if isinstance(x, str) and x]


def _snapshot_payload(
    res: AppExtractionResult,
    *,
    prev_seen_uids: Iterable[str],
    pushed_reviews: list[dict[str, Any]],
    mark_all_observed: bool = False,
) -> dict[str, Any]:
    """Build snapshot payload storing previously seen + actually pushed review UIDs (or all observed in baselineOnly)."""
    merged: dict[str, None] = dict.fromkeys(str(x) for x in prev_seen_uids)
    if mark_all_observed:
        merged.update(dict.fromkeys(str(x) for x in res.all_observed_review_uids))
    for rev in pushed_reviews:
        uid = rev.get("review_uid")
        if uid:
            merged.setdefault(str(uid), None)

    merged_ids = list(merged)
    if len(merged_ids) > MAX_SEEN_IDS_STORED:
        merged_ids = merged_ids[-MAX_SEEN_IDS_STORED:]

    return {
        "schema_version": "1.0",
        "updated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "app_key": res.target.canonical_key,
        "app_name": res.app_name,
        "seen_review_uids": merged_ids,
    }


def _extract_pricing_state(actor_obj: Any) -> tuple[bool | None, set[str], dict[str, Decimal], Decimal | None]:
    """Inspect active pricing & max_total_charge_usd via Actor.get_charging_manager().get_pricing_info()."""
    env_max: Decimal | None = None
    raw_env_max = (os.environ.get("ACTOR_MAX_TOTAL_CHARGE_USD") or "").strip()
    if raw_env_max:
        try:
            env_max = Decimal(raw_env_max)
        except InvalidOperation:
            env_max = None

    get_cm = getattr(actor_obj, "get_charging_manager", None)
    if not callable(get_cm):
        return None, set(), {}, env_max
    try:
        cm = get_cm()
        get_info = getattr(cm, "get_pricing_info", None)
        if not callable(get_info):
            return None, set(), {}, env_max
        pricing_info = get_info()
    except Exception:
        return None, set(), {}, env_max

    if pricing_info is None:
        return None, set(), {}, env_max

    if isinstance(pricing_info, Mapping):
        raw_is_ppe = pricing_info.get("is_pay_per_event")
        if raw_is_ppe is None and "pricingModel" in pricing_info:
            raw_is_ppe = pricing_info.get("pricingModel") == "PAY_PER_EVENT"
        elif raw_is_ppe is None and "pricing_model" in pricing_info:
            raw_is_ppe = pricing_info.get("pricing_model") == "PAY_PER_EVENT"
        is_ppe = raw_is_ppe if isinstance(raw_is_ppe, bool) else None
        events_map = pricing_info.get("per_event_prices")
        if not isinstance(events_map, Mapping):
            ppe_block = pricing_info.get("pricingPerEvent") or pricing_info.get("pricing_per_event")
            if isinstance(ppe_block, Mapping):
                events_map = ppe_block.get("actorChargeEvents") or ppe_block.get("actor_charge_events")
        raw_max = pricing_info.get("max_total_charge_usd")
    else:
        raw_is_ppe = getattr(pricing_info, "is_pay_per_event", None)
        if not isinstance(raw_is_ppe, bool):
            pm = getattr(pricing_info, "pricing_model", None)
            raw_is_ppe = (pm == "PAY_PER_EVENT") if isinstance(pm, str) else None
        is_ppe = raw_is_ppe if isinstance(raw_is_ppe, bool) else None
        events_map = getattr(pricing_info, "per_event_prices", None)
        if not isinstance(events_map, Mapping):
            ppe_block = getattr(pricing_info, "pricing_per_event", None)
            events_map = getattr(ppe_block, "actor_charge_events", None) if ppe_block is not None else None
        raw_max = getattr(pricing_info, "max_total_charge_usd", None)

    max_usd = env_max
    if isinstance(raw_max, Decimal) and raw_max.is_finite():
        max_usd = raw_max if max_usd is None else min(max_usd, raw_max)
    elif isinstance(raw_max, (int, float)):
        d_raw = Decimal(str(raw_max))
        if d_raw.is_finite():
            max_usd = d_raw if max_usd is None else min(max_usd, d_raw)

    configured_events: set[str] = set()
    event_prices: dict[str, Decimal] = {}
    if isinstance(events_map, Mapping):
        for name, val in events_map.items():
            if isinstance(name, str) and val is not None:
                configured_events.add(name)
                if isinstance(val, Decimal) and val.is_finite():
                    event_prices[name] = val
                elif isinstance(val, (int, float)) and not isinstance(val, bool):
                    d_val = Decimal(str(val))
                    if d_val.is_finite():
                        event_prices[name] = d_val
                elif isinstance(val, Mapping) and val.get("eventPriceUsd") is not None:
                    raw_ev_price = val["eventPriceUsd"]
                    if not isinstance(raw_ev_price, bool):
                        try:
                            d_val = Decimal(str(raw_ev_price))
                            if d_val.is_finite():
                                event_prices[name] = d_val
                        except InvalidOperation:
                            pass

    return is_ppe, configured_events, event_prices, max_usd


def _parse_charge_result(charge_res: Any) -> tuple[int, bool]:
    if charge_res is None:
        return 1, False
    if isinstance(charge_res, Mapping):
        raw_count = charge_res.get("charged_count", 0)
        raw_limit = charge_res.get("event_charge_limit_reached", False)
    else:
        raw_count = getattr(charge_res, "charged_count", 0)
        raw_limit = getattr(charge_res, "event_charge_limit_reached", False)

    if isinstance(raw_count, (int, float)) and not isinstance(raw_count, bool):
        charged_count = int(raw_count)
    else:
        try:
            charged_count = int(raw_count)
        except (TypeError, ValueError):
            charged_count = 0

    limit_reached = bool(raw_limit) if isinstance(raw_limit, (bool, int, float)) else False
    return charged_count, limit_reached


def _is_at_home() -> bool:
    return (os.environ.get("APIFY_IS_AT_HOME") or "").strip().lower() in ("1", "true", "yes")


def _is_standby_handler_context(actor_obj: Any) -> bool:
    env_origin = (os.environ.get("APIFY_META_ORIGIN") or "").strip().upper()
    if env_origin:
        return env_origin == "STANDBY"
    cfg = getattr(actor_obj, "configuration", None)
    meta_origin = str(getattr(cfg, "meta_origin", "") or "").strip().upper()
    return meta_origin in ("STANDBY", "")


async def _write_default_kv(
    actor_obj: Any,
    default_kvs: Any,
    key: str,
    value: str,
    content_type: str,
) -> None:
    set_fn = getattr(actor_obj, "set_value", None)
    if callable(set_fn):
        if _supports_kwarg(set_fn, "content_type"):
            await set_fn(key, value, content_type=content_type)
        else:
            await set_fn(key, value)
        return
    if default_kvs is not None:
        kvs_set = getattr(default_kvs, "set_value", None)
        if callable(kvs_set):
            if _supports_kwarg(kvs_set, "content_type"):
                await kvs_set(key, value, content_type=content_type)
            else:
                await kvs_set(key, value)


def _actor_deadline_monotonic(safety_secs: float = 45.0) -> float | None:
    raw = os.environ.get("ACTOR_TIMEOUT_AT")
    if not raw:
        return None
    try:
        timeout_at = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
        if timeout_at.tzinfo is None:
            timeout_at = timeout_at.replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    remaining = (timeout_at - datetime.now(timezone.utc)).total_seconds() - safety_secs
    return time.monotonic() + max(0.0, remaining)


def _is_standby_mode(actor_obj: Any) -> bool:
    env_origin = (os.environ.get("APIFY_META_ORIGIN") or "").strip().upper()
    if env_origin == "STANDBY":
        return True
    cfg = getattr(actor_obj, "configuration", None)
    meta_origin = str(getattr(cfg, "meta_origin", "") or "").strip().upper()
    return meta_origin == "STANDBY"


def _standby_port(actor_obj: Any) -> int:
    raw_port = (os.environ.get("ACTOR_WEB_SERVER_PORT") or "").strip()
    if raw_port.isdigit():
        return int(raw_port)
    cfg = getattr(actor_obj, "configuration", None)
    cfg_port = getattr(cfg, "web_server_port", None)
    if isinstance(cfg_port, int) and cfg_port > 0:
        return cfg_port
    return 4321


def _normalize_tenancy(deployment: Any) -> str:
    """Map an Apify ``run.standby.deployment`` value (e.g. ``MULTI_TENANT_abc``) to a canonical tenancy label."""
    txt = str(deployment or "").strip().upper()
    for label in ("MULTI_TENANT", "SINGLE_TENANT"):
        if txt.startswith(label):
            return label
    return "UNKNOWN"


def _fetch_run_tenancy() -> str:
    """Ask the Apify API which tenancy THIS run was started with (``GET /v2/actor-runs/{ACTOR_RUN_ID}`` -> standby.deployment).

    Apify exposes no tenancy environment variable, so the run record is the only authoritative source. Returns
    ``UNKNOWN`` when the run id / token is missing or the API call fails; never raises.
    """
    run_id = (os.environ.get("ACTOR_RUN_ID") or "").strip()
    token = (os.environ.get("APIFY_TOKEN") or "").strip()
    if not run_id or not token:
        return "UNKNOWN"
    base = (os.environ.get("APIFY_API_PUBLIC_BASE_URL") or "https://api.apify.com").strip().rstrip("/")
    req = urllib.request.Request(
        f"{base}/v2/actor-runs/{urllib.parse.quote(run_id, safe='')}",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:  # noqa: S310 - fixed https Apify API host
            doc = json.loads(resp.read().decode("utf-8", errors="replace"))
        standby = ((doc or {}).get("data") or {}).get("standby")
        return _normalize_tenancy(standby.get("deployment") if isinstance(standby, Mapping) else "")
    except Exception:  # noqa: BLE001 - /health must degrade to UNKNOWN, never crash the server
        return "UNKNOWN"


class _TenancyProbe:
    """Resolve the run tenancy OFF the request path so ``/health`` stays O(1) and never blocks on upstream I/O.

    ``get()`` returns the cached value immediately. While the value is ``UNKNOWN`` it spawns at most one daemon
    refresh thread per ``retry_secs``; the first successful lookup is cached for the life of the run.
    """

    def __init__(self, fetcher: Callable[[], str] | None = None, *, retry_secs: float = 20.0) -> None:
        self._fetcher = fetcher or _fetch_run_tenancy
        self._retry_secs = retry_secs
        self._value = "UNKNOWN"
        self._last_attempt = float("-inf")
        self._inflight = False
        self._lock = threading.Lock()

    def _refresh(self) -> None:
        try:
            value = _normalize_tenancy(self._fetcher())
        except Exception:  # noqa: BLE001
            value = "UNKNOWN"
        with self._lock:
            if value != "UNKNOWN":
                self._value = value
            self._inflight = False

    def get(self) -> str:
        with self._lock:
            if self._value != "UNKNOWN":
                return self._value
            now = time.monotonic()
            if self._inflight or now - self._last_attempt < self._retry_secs:
                return self._value
            self._inflight = True
            self._last_attempt = now
        threading.Thread(target=self._refresh, name="tenancy-probe", daemon=True).start()
        return "UNKNOWN"


def build_standby_http_server(
    actor_obj: Any,
    *,
    host: str = "0.0.0.0",
    port: int = 4321,
    client: StoreHttpClient | None = None,
    loop: asyncio.AbstractEventLoop | None = None,
    tenancy_probe: _TenancyProbe | None = None,
) -> ThreadingHTTPServer:
    """Create a stdlib ThreadingHTTPServer serving Apify readiness probes and /mcp Streamable HTTP."""
    shared_client = client or StoreHttpClient()
    # Standby billing is charge-BEFORE-deliver (see src/standby_billing.py). It is mandatory whenever the run is
    # pay-per-event: no request id / no charge channel / charge failure => the data is withheld, never given away.
    is_ppe, configured_events, event_prices, max_total_charge_usd = _extract_pricing_state(actor_obj)
    billing = StandbyBilling(
        actor_obj,
        loop,
        required=hasattr(actor_obj, "charge") and is_ppe is True,
        configured_events=configured_events,
        event_prices=event_prices,
        max_total_charge_usd=max_total_charge_usd,
    )
    billable_tool = "extract_app_reviews_and_churn_radar"
    probe = tenancy_probe if tenancy_probe is not None else _TenancyProbe()
    tools_semaphore = threading.BoundedSemaphore(8)

    class _StandbyMCPHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_bytes(
            self,
            status: int,
            content_type: str,
            data: bytes,
            *,
            extra_headers: Mapping[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
            self.end_headers()
            if data:
                self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            path = urllib.parse.urlparse(self.path).path
            if "x-apify-container-server-readiness-probe" in {k.lower(): v for k, v in self.headers.items()}:
                self._send_bytes(200, "text/plain; charset=utf-8", b"ok")
                return
            if path in ("/", "/health", "/healthz"):
                # O(1): no upstream call. billing_ready is true ONLY when the PPE charge path is usable; tenancy comes
                # from the cached run record (UNKNOWN until resolved) so an external gate can verify both.
                health = {
                    "status": "ok",
                    "mcp_path": "/mcp",
                    "billing_ready": bool(billing.is_ready()),
                    "billing_required": bool(billing.required),
                    "required": bool(billing.required),
                    "tenancy": probe.get(),
                }
                body = json.dumps(health).encode("utf-8")
                self._send_bytes(200, "application/json; charset=utf-8", body)
                return
            if path == "/mcp":
                self._send_bytes(405, "application/json; charset=utf-8", b'{"error":"Method Not Allowed: POST /mcp"}')
                return
            self._send_bytes(404, "application/json; charset=utf-8", b'{"error":"Not Found"}')

        def do_DELETE(self) -> None:  # noqa: N802
            self._send_bytes(204, "text/plain; charset=utf-8", b"")

        def do_POST(self) -> None:  # noqa: N802
            path = urllib.parse.urlparse(self.path).path
            if path not in ("/mcp", "/"):
                self._send_bytes(404, "application/json; charset=utf-8", b'{"error":"Not Found"}')
                return

            try:
                content_len = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self._send_bytes(400, "application/json; charset=utf-8", b'{"error":"Invalid Content-Length"}')
                return
            if content_len < 0 or content_len > MAX_HTTP_BODY_BYTES:
                self._send_bytes(413, "application/json; charset=utf-8", b'{"error":"Payload Too Large"}')
                return

            raw = self.rfile.read(content_len) if content_len > 0 else b""
            try:
                req_obj = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                err = json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
                self._send_bytes(200, "application/json; charset=utf-8", err.encode("utf-8"))
                return

            if isinstance(req_obj, list):
                err = json.dumps(
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request: batches unsupported"}}
                )
                self._send_bytes(200, "application/json; charset=utf-8", err.encode("utf-8"))
                return

            is_tools_call = isinstance(req_obj, dict) and req_obj.get("method") == "tools/call"
            if not is_tools_call:
                resp_obj = handle_mcp_request(req_obj, client=shared_client, billing=None)
                if resp_obj is None:
                    self._send_bytes(202, "application/json; charset=utf-8", b"")
                    return
                out = json.dumps(resp_obj, ensure_ascii=False).encode("utf-8")
                self._send_bytes(200, "application/json; charset=utf-8", out)
                return

            if not tools_semaphore.acquire(blocking=False):
                busy_body = json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": req_obj.get("id"),
                        "error": {"code": -32000, "message": "Server busy: concurrency limit (8) reached"},
                    }
                ).encode("utf-8")
                self._send_bytes(
                    503,
                    "application/json; charset=utf-8",
                    busy_body,
                    extra_headers={"Retry-After": "2"},
                )
                return

            try:
                session = None
                if "id" in req_obj:
                    params = req_obj.get("params")
                    tname = str(params.get("name") or "") if isinstance(params, dict) else ""
                    if tname == billable_tool:
                        if _is_at_home() and _is_standby_handler_context(actor_obj) and (
                            is_ppe is not True or not billing.is_ready()
                        ):
                            misconfigured = {
                                "error": "billing_misconfigured",
                                "message": "Pay-per-event billing is not properly configured for this Standby run; no data was fetched or delivered.",
                            }
                            body = json.dumps(
                                {
                                    "jsonrpc": "2.0",
                                    "id": req_obj.get("id"),
                                    "result": _mcp_text_result(misconfigured, is_error=True),
                                },
                                ensure_ascii=False,
                            ).encode("utf-8")
                            self._send_bytes(200, "application/json; charset=utf-8", body)
                            return

                        if billing.required or billing.is_multi_tenant:
                            actor_request_id = (self.headers.get("X-Actor-Request-ID") or "").strip()
                            if not actor_request_id:
                                # Policy: no request id => the charge cannot be attributed => refuse BEFORE any upstream call.
                                refusal = {
                                    "error": "missing_request_id",
                                    "message": "This pay-per-event tool requires the X-Actor-Request-ID header; no data was fetched or charged.",
                                }
                                body = json.dumps(
                                    {
                                        "jsonrpc": "2.0",
                                        "id": req_obj.get("id"),
                                        "result": _mcp_text_result(refusal, is_error=True),
                                    },
                                    ensure_ascii=False,
                                ).encode("utf-8")
                                self._send_bytes(200, "application/json; charset=utf-8", body)
                                return
                            session = billing.session(actor_request_id)

                resp_obj = handle_mcp_request(req_obj, client=shared_client, billing=session)
                if resp_obj is None:
                    self._send_bytes(202, "application/json; charset=utf-8", b"")
                    return

                out = json.dumps(resp_obj, ensure_ascii=False).encode("utf-8")
                self._send_bytes(200, "application/json; charset=utf-8", out)
            finally:
                tools_semaphore.release()

    server = ThreadingHTTPServer((host, port), _StandbyMCPHandler)
    server.daemon_threads = True
    return server


async def _run_standby_session(actor_obj: Any, *, client: StoreHttpClient | None = None) -> None:
    port = _standby_port(actor_obj)
    loop = asyncio.get_running_loop()
    server = build_standby_http_server(actor_obj, host="0.0.0.0", port=port, client=client, loop=loop)
    log = getattr(actor_obj, "log", None)
    if log and hasattr(log, "info"):
        log.info(f"Starting Standby MCP Streamable HTTP server on 0.0.0.0:{port} (/mcp)")

    stop_event = asyncio.Event()
    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                loop.add_signal_handler(sig, stop_event.set)
            except (NotImplementedError, RuntimeError):
                pass

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        await stop_event.wait()
    except (asyncio.CancelledError, KeyboardInterrupt):
        pass
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


async def _run_actor_session(
    actor_obj: Any,
    *,
    client: StoreHttpClient | None = None,
    extract_fn: Callable[..., AppExtractionResult] | None = None,
) -> dict[str, Any]:
    if _is_standby_mode(actor_obj):
        await _run_standby_session(actor_obj, client=client)
        return {"mode": "standby"}

    actor_input: dict[str, Any] = await actor_obj.get_input() or {}

    log = getattr(actor_obj, "log", None)

    def _warn(msg: str) -> None:
        if log and hasattr(log, "warning"):
            log.warning(msg)

    apps = _normalize_apps_input(actor_input.get("apps"))
    try:
        countries = normalize_countries(actor_input.get("countries"))
    except ValueError as exc:
        _warn(f"Invalid countries ({exc}); falling back to ['us'].")
        countries = ["us"]

    try:
        max_reviews = coerce_bounded_int(
            actor_input.get("maxReviewsPerApp"),
            default=DEFAULT_MAX_REVIEWS_PER_APP,
            minimum=1,
            maximum=MAX_REVIEWS_PER_APP_CAP,
            name="maxReviewsPerApp",
        )
    except ValueError as exc:
        _warn(f"Invalid maxReviewsPerApp ({exc}); falling back to {DEFAULT_MAX_REVIEWS_PER_APP}.")
        max_reviews = DEFAULT_MAX_REVIEWS_PER_APP

    try:
        min_sample = coerce_bounded_int(
            actor_input.get("minSamplePerVersion"),
            default=DEFAULT_MIN_SAMPLE_PER_VERSION,
            minimum=1,
            maximum=500,
            name="minSamplePerVersion",
        )
    except ValueError as exc:
        _warn(f"Invalid minSamplePerVersion ({exc}); falling back to {DEFAULT_MIN_SAMPLE_PER_VERSION}.")
        min_sample = DEFAULT_MIN_SAMPLE_PER_VERSION

    only_new_reviews = bool(actor_input.get("onlyNewReviews", False))
    baseline_only = bool(actor_input.get("baselineOnly", False))
    include_radar = bool(actor_input.get("includeChurnRadar", False))
    monitor_key = str(actor_input.get("monitorKey") or "default-churn-monitor")

    if baseline_only:
        only_new_reviews = False

    is_ppe, configured_events, event_prices, max_total_charge_usd = _extract_pricing_state(actor_obj)
    charging_enabled = hasattr(actor_obj, "charge") and (is_ppe is not False)
    charge_review_event = (not configured_events) or ("review_extracted" in configured_events)
    charge_radar_event = (not configured_events) or ("app_radar_synthesized" in configured_events)

    run_deadline = _actor_deadline_monotonic()
    http_client = client or StoreHttpClient()
    resolved_extract = extract_fn or extract_app_reviews

    snapshot_kvs: Any = None

    async def _get_snapshot_kvs() -> Any:
        nonlocal snapshot_kvs
        if snapshot_kvs is None:
            snapshot_kvs = await actor_obj.open_key_value_store(name=SNAPSHOT_KV_STORE_NAME)
        return snapshot_kvs

    default_kvs: Any = None
    exhausted_events: set[str] = set()
    stop_due_to_limit = False
    total_spent_usd = Decimal(0)
    pushed_reviews_all: list[dict[str, Any]] = []
    pushed_radars_all: list[dict[str, Any]] = []
    app_summaries: list[dict[str, Any]] = []
    delivered_review_uids: set[str] = set()

    def _cm_limit_reached(event_name: str) -> bool:
        get_cm = getattr(actor_obj, "get_charging_manager", None)
        if callable(get_cm):
            try:
                cm = get_cm()
                fn = getattr(cm, "is_event_charge_limit_reached", None)
                if callable(fn) and fn(event_name):
                    return True
            except Exception:
                pass
        if max_total_charge_usd is not None and event_name in event_prices:
            if total_spent_usd + event_prices[event_name] > max_total_charge_usd:
                return True
        return False

    async def _charge_before_push(event_name: str, context_label: str) -> bool:
        nonlocal total_spent_usd
        if not charging_enabled:
            return True
        if event_name in exhausted_events or _cm_limit_reached(event_name):
            exhausted_events.add(event_name)
            _warn(f"{event_name} budget exhausted before {context_label}; stopping.")
            return False
        charge_res = await actor_obj.charge(event_name=event_name, count=1)
        charged_count, limit_reached = _parse_charge_result(charge_res)
        if charged_count > 0 and event_name in event_prices:
            total_spent_usd += event_prices[event_name] * charged_count
        if limit_reached:
            exhausted_events.add(event_name)
        if charged_count == 0:
            exhausted_events.add(event_name)
            _warn(f"Charge limit reached before pushing {context_label} ({event_name}); stopping.")
            return False
        return True

    schema_broken_apps = 0

    for target in apps:
        if stop_due_to_limit or (charge_review_event and "review_extracted" in exhausted_events):
            break
        if run_deadline is not None and time.monotonic() >= run_deadline:
            _warn("Run time budget exhausted; remaining apps skipped.")
            break

        snap_key = _safe_kv_key(monitor_key, target.canonical_key)
        prev_seen: list[str] = []
        if only_new_reviews or baseline_only:
            kvs = await _get_snapshot_kvs()
            prev_doc = await kvs.get_value(snap_key)
            prev_seen = _snapshot_seen_list(prev_doc)

        res = await asyncio.to_thread(
            resolved_extract,
            http_client,
            target,
            countries=countries,
            max_reviews_per_app=max_reviews,
            only_new_reviews=only_new_reviews,
            seen_review_uids=set(prev_seen),
            baseline=baseline_only,
            deadline=run_deadline,
        )

        # Zero-Charge Circuit Breaker: zero charge, zero KV write, return upstream_schema_changed error!
        if res.status == "upstream_schema_changed":
            schema_broken_apps += 1
            app_summaries.append(
                {
                    "app_key": target.canonical_key,
                    "app_name": res.app_name,
                    "status": "upstream_schema_changed",
                    "error": "upstream_schema_changed",
                    "reviews_pushed": 0,
                    "classified_ratio": 0.0,
                    "radar_status": "skipped",
                    "regression_detected": False,
                }
            )
            continue

        if res.status == "app_not_found":
            app_summaries.append(
                {
                    "app_key": target.canonical_key,
                    "app_name": res.app_name,
                    "status": "app_not_found",
                    "error": "app_not_found",
                    "reviews_pushed": 0,
                    "classified_ratio": 0.0,
                    "radar_status": "skipped",
                    "regression_detected": False,
                }
            )
            continue

        candidate_reviews = (
            []
            if baseline_only
            else [
                r
                for r in res.reviews
                if r.get("review_uid") and r["review_uid"] not in delivered_review_uids
            ]
        )

        pushed_for_app: list[dict[str, Any]] = []
        for rev in candidate_reviews:
            uid = str(rev["review_uid"])
            if charging_enabled and charge_review_event:
                ok = await _charge_before_push("review_extracted", uid)
                if not ok:
                    stop_due_to_limit = True
                    break
            await actor_obj.push_data(rev)
            delivered_review_uids.add(uid)
            pushed_for_app.append(rev)
            pushed_reviews_all.append(rev)

        # Update named KV snapshot honestly (only actually pushed UIDs, or all observed in baselineOnly).
        if res.status in ("extracted", "no_new_reviews") and (
            res.all_observed_review_uids or pushed_for_app or prev_seen
        ):
            kvs = await _get_snapshot_kvs()
            snap_doc = _snapshot_payload(
                res,
                prev_seen_uids=prev_seen,
                pushed_reviews=pushed_for_app,
                mark_all_observed=baseline_only,
            )
            await kvs.set_value(snap_key, snap_doc)

        radar_status = "skipped"
        regression_detected = False
        radar_obj: dict[str, Any] | None = None

        if include_radar and not baseline_only and not stop_due_to_limit and len(pushed_for_app) >= 1:
            radar_obj = synthesize_app_churn_radar(
                res,
                reviews_override=pushed_for_app,
                min_sample_per_version=min_sample,
            )
            radar_status = str(radar_obj.get("radar_status") or "insufficient_sample")
            regression_detected = bool(radar_obj.get("regression_detected", False))

            if radar_status == "synthesized":
                allowed = True
                if charging_enabled and charge_radar_event:
                    allowed = await _charge_before_push("app_radar_synthesized", f"radar:{target.canonical_key}")
                    if not allowed:
                        stop_due_to_limit = True
                        radar_status = "charge_limit_reached"
                if allowed:
                    await actor_obj.push_data(radar_obj)
                    pushed_radars_all.append(radar_obj)

        app_summary: dict[str, Any] = {
            "app_key": target.canonical_key,
            "app_name": res.app_name,
            "status": res.status,
            "reviews_pushed": len(pushed_for_app),
            "classified_ratio": res.classified_ratio,
            "radar_status": radar_status,
            "regression_detected": regression_detected,
        }
        if radar_obj is not None:
            app_summary["churn_radar"] = radar_obj
        if res.error:
            app_summary["error"] = res.error
        app_summaries.append(app_summary)

    # Zero-Charge Circuit Breaker: if every app tripped upstream_schema_changed, do NOT write any KV records!
    all_schema_broken = bool(apps) and schema_broken_apps == len(apps)
    if all_schema_broken:
        if hasattr(actor_obj, "exit_code"):
            actor_obj.exit_code = 1
        if hasattr(actor_obj, "status_message"):
            actor_obj.status_message = "upstream_schema_changed: Google Play HTML & oCPfdb schemas deviated"
        return {
            "status": "upstream_schema_changed",
            "error": "upstream_schema_changed",
            "apps": app_summaries,
        }

    if not callable(getattr(actor_obj, "set_value", None)):
        default_kvs = await actor_obj.open_key_value_store()

    await _write_default_kv(
        actor_obj,
        default_kvs,
        "CHURN_RADAR_SUMMARY.json",
        build_kv_churn_radar_summary_json(app_summaries, pushed_radars_all, monitor_key=monitor_key),
        "application/json; charset=utf-8",
    )
    await _write_default_kv(
        actor_obj,
        default_kvs,
        "CHURN_RADAR_REPORT.md",
        build_kv_churn_radar_report_md(app_summaries, pushed_reviews_all, monitor_key=monitor_key),
        "text/markdown; charset=utf-8",
    )

    return {
        "status": "ok",
        "apps": app_summaries,
        "reviews_pushed": len(pushed_reviews_all),
        "radars_pushed": len(pushed_radars_all),
    }


async def run_apify_actor(
    *,
    actor: Any | None = None,
    client: StoreHttpClient | None = None,
    extract_fn: Callable[..., AppExtractionResult] | None = None,
) -> dict[str, Any]:
    if actor is None:
        from apify import Actor as _default_actor  # type: ignore[import-not-found]

        async with _default_actor:
            return await _run_actor_session(_default_actor, client=client, extract_fn=extract_fn)

    if hasattr(actor, "__aenter__"):
        async with actor:
            return await _run_actor_session(actor, client=client, extract_fn=extract_fn)
    return await _run_actor_session(actor, client=client, extract_fn=extract_fn)


def _read_local_snapshot_file(path: Path | None) -> Any:
    if path is None or not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def run_local_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local 0-credit CLI for App Release-Regression & Churn Radar MCP")
    parser.add_argument("apps", nargs="*", help="App IDs, package IDs, or store URLs (defaults to Spotify)")
    parser.add_argument("--ios", default="", help="Explicit iOS App Store ID")
    parser.add_argument("--gp", default="", help="Explicit Google Play package ID")
    parser.add_argument("--countries", default="us", help="Comma-separated iOS country codes (max 10)")
    parser.add_argument("--max-reviews", type=int, default=DEFAULT_MAX_REVIEWS_PER_APP)
    parser.add_argument("--radar", action="store_true", help="Synthesize version comparison churn radar")
    parser.add_argument("--min-sample", type=int, default=DEFAULT_MIN_SAMPLE_PER_VERSION)
    parser.add_argument("--only-new", action="store_true", help="Only output reviews not in --snapshot-dir")
    parser.add_argument("--baseline", action="store_true", help="Record baseline snapshot without returning reviews")
    parser.add_argument("--snapshot-dir", default="", help="Local directory for app-churn-snapshots JSON files")
    parser.add_argument("--standby", action="store_true", help="Run local Standby HTTP MCP server on --port")
    parser.add_argument("--port", type=int, default=4321)
    args = parser.parse_args(argv)

    if args.standby:
        class _LocalActor:
            pass
        srv = build_standby_http_server(_LocalActor(), host="127.0.0.1", port=args.port)
        print(f"Standby MCP listening on http://127.0.0.1:{args.port}/mcp", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            srv.shutdown()
            srv.server_close()
        return 0

    if args.baseline and not args.snapshot_dir:
        parser.error("--baseline requires --snapshot-dir")

    targets: list[AppTarget] = []
    if args.ios or args.gp:
        targets.append(
            normalize_app_target(
                {"name": args.gp or args.ios, "iosAppId": args.ios or None, "googlePlayId": args.gp or None}
            )
        )
    elif args.apps:
        targets.extend(normalize_app_target(a) for a in args.apps)
    else:
        targets.append(normalize_app_target(DEFAULT_EXAMPLE_APP))

    countries = normalize_countries(args.countries)
    snap_dir = Path(args.snapshot_dir) if args.snapshot_dir else None
    if snap_dir:
        snap_dir.mkdir(parents=True, exist_ok=True)

    http_client = StoreHttpClient()
    output_apps: list[dict[str, Any]] = []
    any_schema_error = False

    for target in targets:
        snap_key = _safe_kv_key("local", target.canonical_key)
        snap_file = (snap_dir / f"{snap_key}.json") if snap_dir else None
        prev_seen = _snapshot_seen_list(_read_local_snapshot_file(snap_file))

        res = extract_app_reviews(
            http_client,
            target,
            countries=countries,
            max_reviews_per_app=args.max_reviews,
            only_new_reviews=False if args.baseline else args.only_new,
            seen_review_uids=set(prev_seen),
            baseline=args.baseline,
        )

        if res.status == "upstream_schema_changed":
            any_schema_error = True
            output_apps.append(
                {
                    "app_name": res.app_name,
                    "status": "upstream_schema_changed",
                    "error": "upstream_schema_changed",
                    "reviews": [],
                }
            )
            continue

        if snap_dir and res.status in ("extracted", "no_new_reviews") and (
            res.all_observed_review_uids or res.reviews or prev_seen
        ):
            snap_doc = _snapshot_payload(
                res,
                prev_seen_uids=prev_seen,
                pushed_reviews=[] if args.baseline else res.reviews,
                mark_all_observed=args.baseline,
            )
            assert snap_file is not None
            snap_file.write_text(json.dumps(snap_doc, indent=2), encoding="utf-8")

        entry: dict[str, Any] = {
            "app_name": res.app_name,
            "app_key": target.canonical_key,
            "status": res.status,
            "classified_ratio": res.classified_ratio,
            "reviews_count": len(res.reviews),
            "reviews": res.reviews,
        }
        if args.radar and not args.baseline and res.reviews:
            entry["churn_radar"] = synthesize_app_churn_radar(res, min_sample_per_version=args.min_sample)
        if res.error:
            entry["error"] = res.error
        output_apps.append(entry)

    print(json.dumps({"apps": output_apps}, ensure_ascii=False, indent=2))
    return 1 if any_schema_error and len(output_apps) == 1 else 0


if __name__ == "__main__":
    try:
        import apify  # noqa: F401

        run_as_actor = len(sys.argv) <= 1 and (
            os.environ.get("APIFY_IS_AT_HOME") == "1"
            or os.environ.get("APIFY_META_ORIGIN") == "STANDBY"
            or bool(os.environ.get("APIFY_LOCAL_STORAGE_DIR"))
            or bool(os.environ.get("ACTOR_TEST_PAY_PER_EVENT"))
        )
        if run_as_actor:
            asyncio.run(run_apify_actor())
        else:
            raise SystemExit(run_local_cli())
    except ImportError:
        raise SystemExit(run_local_cli())
