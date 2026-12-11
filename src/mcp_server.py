#!/usr/bin/env python3
"""JSON-RPC 2.0 MCP Server (Stdio + shared handler for Apify Standby Streamable HTTP)."""

from __future__ import annotations

import dataclasses
import json
import sys
import time
from typing import Any

from . import __version__
from .http_client import StoreHttpClient
from .radar import AppExtractionResult, _compute_classified_ratio, extract_app_reviews, synthesize_app_churn_radar
from .standby_billing import BillingError, BillingSession
from .security import (
    DEFAULT_MAX_REVIEWS_PER_APP,
    DEFAULT_MIN_SAMPLE_PER_VERSION,
    MAX_REVIEWS_PER_APP_CAP,
    coerce_bounded_int,
    normalize_app_target,
    normalize_countries,
)

MCP_TIME_BUDGET_SECS = 55.0
SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "extract_app_reviews_and_churn_radar",
        "description": (
            "Extract PII-scrubbed iOS App Store (<=500 reviews/storefront, max 10 storefronts) and "
            "Google Play (details + oCPfdb) reviews, deterministically classify English complaints into "
            "7 categories with negation handling, and optionally synthesize version-to-version churn radar "
            "(gated at >=30 reviews per compared version; returns insufficient_sample below threshold)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "apps": {
                    "type": "array",
                    "description": "Target apps (objects with iosAppId / googlePlayId / name, or Store URLs/IDs).",
                    "items": {
                        "type": ["object", "string"],
                        "properties": {
                            "name": {"type": "string"},
                            "iosAppId": {"type": "string"},
                            "googlePlayId": {"type": "string"},
                        },
                    },
                },
                "countries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": ["us"],
                    "maxItems": 10,
                },
                "maxReviewsPerApp": {
                    "type": "integer",
                    "default": DEFAULT_MAX_REVIEWS_PER_APP,
                    "minimum": 1,
                    "maximum": MAX_REVIEWS_PER_APP_CAP,
                },
                "includeChurnRadar": {"type": "boolean", "default": False},
                "minSamplePerVersion": {
                    "type": "integer",
                    "default": DEFAULT_MIN_SAMPLE_PER_VERSION,
                    "minimum": 1,
                    "maximum": 500,
                },
            },
            "required": ["apps"],
        },
    },
    {
        "name": "inspect_app_store_metadata",
        "description": (
            "Fetch current store rating, review counts, version, and Google Play 1-to-5 star histogram "
            "for an iOS App Store ID and/or Google Play package ID without pulling review pages."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "app": {
                    "type": ["object", "string"],
                    "description": "App object ({name, iosAppId, googlePlayId}) or store URL/ID.",
                },
                "countries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": ["us"],
                    "maxItems": 10,
                },
            },
            "required": ["app"],
        },
    },
]


class _RpcError(Exception):
    """Raised inside JSON-RPC handling to return a structured JSON-RPC 2.0 error."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _error_response(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _ok_response(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _text_result(payload: dict[str, Any], *, is_error: bool = False) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
        "isError": is_error,
    }


def _arg_bool(args: dict[str, Any], name: str, default: bool) -> bool:
    raw = args.get(name)
    if raw is None:
        return default
    if not isinstance(raw, bool):
        raise _RpcError(-32602, f"Invalid argument {name}: expected boolean")
    return raw


def _arg_countries(args: dict[str, Any]) -> list[str]:
    raw = args.get("countries")
    if raw is None:
        return ["us"]
    try:
        return normalize_countries(raw)
    except ValueError as exc:
        raise _RpcError(-32602, f"Invalid argument countries: {exc}") from exc


def _arg_apps(args: dict[str, Any]) -> list[Any]:
    raw = args.get("apps")
    if raw is None:
        raise _RpcError(-32602, "Missing required argument: apps")
    if not isinstance(raw, list) or not raw:
        raise _RpcError(-32602, "Invalid argument apps: expected non-empty array")
    validated: list[Any] = []
    for item in raw:
        try:
            validated.append(normalize_app_target(item))
        except ValueError as exc:
            raise _RpcError(-32602, f"Invalid app entry in apps: {exc}") from exc
    return validated


def _platform_meta_dict(res: AppExtractionResult) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    if res.ios_result is not None:
        meta["ios"] = {
            "app_id": res.ios_result.target_id,
            "status": res.ios_result.status,
            "current_version": res.ios_result.current_version,
            "store_rating": res.ios_result.store_rating,
            "total_ratings": res.ios_result.total_ratings,
            "error": res.ios_result.error,
        }
    if res.google_play_result is not None:
        meta["android"] = {
            "package_id": res.google_play_result.target_id,
            "status": res.google_play_result.status,
            "store_rating": res.google_play_result.store_rating,
            "total_ratings": res.google_play_result.total_ratings,
            "total_reviews": res.google_play_result.total_reviews,
            "rating_histogram": res.google_play_result.rating_histogram,
            "error": res.google_play_result.error,
        }
    return meta


def _radar_withheld(status: str, *, error: str | None = None, detail: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "record_type": "app_churn_radar",
        "radar_status": status,
        "eligible_for_charge": False,
    }
    if error:
        out["error"] = error
    if detail:
        out["error_detail"] = detail
    return out


def _call_extract_reviews(
    args: dict[str, Any],
    client: StoreHttpClient,
    billing: BillingSession | None = None,
) -> dict[str, Any]:
    """Run the extract tool. With ``billing`` set (Standby PPE), every review/radar is charged BEFORE delivery."""
    targets = _arg_apps(args)
    countries = _arg_countries(args)
    try:
        max_reviews = coerce_bounded_int(
            args.get("maxReviewsPerApp"),
            default=DEFAULT_MAX_REVIEWS_PER_APP,
            minimum=1,
            maximum=MAX_REVIEWS_PER_APP_CAP,
            name="maxReviewsPerApp",
        )
        min_sample = coerce_bounded_int(
            args.get("minSamplePerVersion"),
            default=DEFAULT_MIN_SAMPLE_PER_VERSION,
            minimum=1,
            maximum=500,
            name="minSamplePerVersion",
        )
    except ValueError as exc:
        raise _RpcError(-32602, str(exc)) from exc
    include_radar = _arg_bool(args, "includeChurnRadar", False)
    deadline = time.monotonic() + MCP_TIME_BUDGET_SECS

    apps_out: list[dict[str, Any]] = []
    any_deadline = False
    schema_errors = 0
    billing_errors: list[dict[str, str]] = []
    charge_limit_reached = False

    for target in targets:
        if billing is not None and (billing_errors or billing.budget_exhausted):
            # Never fetch (or deliver) anything we can no longer charge for.
            apps_out.append(
                {
                    "app_name": target.display_name,
                    "status": "billing_error" if billing_errors else "charge_limit_reached",
                    "reviews_count": 0,
                    "reviews": [],
                }
            )
            continue
        if time.monotonic() >= deadline:
            any_deadline = True
            apps_out.append(
                {
                    "app_name": target.display_name,
                    "status": "deadline_reached",
                    "deadline_reached": True,
                    "reviews": [],
                }
            )
            continue

        try:
            res = extract_app_reviews(
                client,
                target,
                countries=countries,
                max_reviews_per_app=max_reviews,
                deadline=deadline,
            )
        except Exception as exc:  # noqa: BLE001
            apps_out.append(
                {
                    "app_name": target.display_name,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "reviews": [],
                }
            )
            continue

        if res.deadline_reached:
            any_deadline = True
        if res.status == "upstream_schema_changed":
            schema_errors += 1

        app_charge_limited = False
        if billing is not None and res.status == "extracted" and res.reviews:
            try:
                allowed = billing.charge_reviews(len(res.reviews))
            except BillingError as exc:
                billing_errors.append({"app_name": res.app_name, "error": exc.code, "detail": str(exc)})
                apps_out.append(
                    {
                        "app_name": res.app_name,
                        "app_key": res.target.canonical_key,
                        "status": "billing_error",
                        "error": exc.code,
                        "error_detail": str(exc),
                        "reviews_count": 0,
                        "reviews": [],
                    }
                )
                continue
            if allowed < len(res.reviews):
                app_charge_limited = True
                charge_limit_reached = True
                kept = res.reviews[:allowed]
                res = dataclasses.replace(res, reviews=kept, classified_ratio=_compute_classified_ratio(kept))

        entry: dict[str, Any] = {
            "app_name": res.app_name,
            "app_key": res.target.canonical_key,
            "ios_app_id": res.target.ios_app_id,
            "google_play_id": res.target.google_play_id,
            "status": res.status,
            "classified_ratio": res.classified_ratio,
            "reviews_count": len(res.reviews),
            "store_metadata": _platform_meta_dict(res),
            "reviews": res.reviews,
        }
        if res.deadline_reached:
            entry["deadline_reached"] = True
        if res.error:
            entry["error"] = res.error
        if app_charge_limited:
            entry["charge_limit_reached"] = True
        if include_radar and res.status not in ("app_not_found", "upstream_schema_changed", "error"):
            if app_charge_limited:
                entry["churn_radar"] = _radar_withheld("charge_limit_reached")
            else:
                radar = synthesize_app_churn_radar(res, min_sample_per_version=min_sample)
                if billing is not None and radar.get("radar_status") == "synthesized":
                    try:
                        if not billing.charge_radar():
                            charge_limit_reached = True
                            radar = _radar_withheld("charge_limit_reached")
                    except BillingError as exc:
                        billing_errors.append({"app_name": res.app_name, "error": exc.code, "detail": str(exc)})
                        radar = _radar_withheld("billing_error", error=exc.code, detail=str(exc))
                entry["churn_radar"] = radar
        apps_out.append(entry)

    payload: dict[str, Any] = {
        "apps": apps_out,
        "deadline_reached": any_deadline,
        "time_budget_secs": MCP_TIME_BUDGET_SECS,
    }
    if billing is not None:
        payload["billing"] = {"charge_limit_reached": charge_limit_reached, "errors": billing_errors}
    all_schema_broken = bool(schema_errors and schema_errors == len(targets))
    if all_schema_broken:
        payload["error"] = "upstream_schema_changed"
    elif billing_errors:
        payload["error"] = "billing_error"
    return _text_result(payload, is_error=all_schema_broken or bool(billing_errors))


def _call_inspect_metadata(args: dict[str, Any], client: StoreHttpClient) -> dict[str, Any]:
    raw_app = args.get("app")
    if raw_app is None:
        raise _RpcError(-32602, "Missing required argument: app")
    try:
        target = normalize_app_target(raw_app)
    except ValueError as exc:
        raise _RpcError(-32602, f"Invalid argument app: {exc}") from exc
    countries = _arg_countries(args)
    deadline = time.monotonic() + MCP_TIME_BUDGET_SECS

    res = extract_app_reviews(
        client,
        target,
        countries=countries,
        max_reviews_per_app=1,
        metadata_only=True,
        deadline=deadline,
    )
    payload: dict[str, Any] = {
        "app_name": res.app_name,
        "app_key": res.target.canonical_key,
        "status": res.status,
        "store_metadata": _platform_meta_dict(res),
    }
    if res.error:
        payload["error"] = res.error
    return _text_result(payload, is_error=(res.status == "upstream_schema_changed"))


def _dispatch(
    method: str,
    params: Any,
    client: StoreHttpClient | None,
    billing: BillingSession | None = None,
) -> dict[str, Any]:
    if method == "initialize":
        req_ver = params.get("protocolVersion") if isinstance(params, dict) else None
        proto_ver = req_ver if isinstance(req_ver, str) and req_ver in SUPPORTED_PROTOCOL_VERSIONS else "2024-11-05"
        return {
            "protocolVersion": proto_ver,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "app-release-churn-radar-mcp", "version": __version__},
        }
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": MCP_TOOLS}
    if method == "tools/call":
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise _RpcError(-32602, "Invalid params: expected object")
        tname = params.get("name")
        if not isinstance(tname, str) or not tname:
            raise _RpcError(-32602, "Invalid params: missing tool name")
        args = params.get("arguments")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise _RpcError(-32602, "Invalid params: arguments must be an object")
        if tname not in ("extract_app_reviews_and_churn_radar", "inspect_app_store_metadata"):
            raise _RpcError(-32602, f"Unknown tool: {tname}")
        http_client = client or StoreHttpClient()
        if tname == "extract_app_reviews_and_churn_radar":
            return _call_extract_reviews(args, http_client, billing)
        return _call_inspect_metadata(args, http_client)
    raise _RpcError(-32601, f"Method not found: {method}")


def handle_mcp_request(
    req: Any,
    *,
    client: StoreHttpClient | None = None,
    billing: BillingSession | None = None,
) -> dict[str, Any] | None:
    """Handle one JSON-RPC 2.0 message. Never raises; returns None for notifications (no `id`)."""
    if not isinstance(req, dict):
        return _error_response(None, -32600, "Invalid Request")
    if "id" not in req:
        return None
    req_id = req.get("id")
    method = req.get("method")

    try:
        if not isinstance(method, str) or not method:
            raise _RpcError(-32600, "Invalid Request: missing method")
        return _ok_response(req_id, _dispatch(method, req.get("params"), client, billing))
    except _RpcError as exc:
        return _error_response(req_id, exc.code, exc.message)
    except Exception as exc:  # noqa: BLE001
        return _error_response(req_id, -32603, f"Internal error: {type(exc).__name__}: {exc}")


def process_line(line: str, *, client: StoreHttpClient | None = None) -> str | None:
    """Parse one stdio JSON line and return serialized JSON-RPC response (or None for notifications)."""
    try:
        req = json.loads(line)
    except json.JSONDecodeError:
        return json.dumps(_error_response(None, -32700, "Parse error"))
    if isinstance(req, list):
        return json.dumps(_error_response(None, -32600, "Invalid Request: batches are not supported"))
    resp = handle_mcp_request(req, client=client)
    return None if resp is None else json.dumps(resp, ensure_ascii=False)


def main() -> int:
    for stream in (sys.stdin, sys.stdout):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8")
    shared_client = StoreHttpClient()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        out = process_line(line, client=shared_client)
        if out is not None:
            sys.stdout.write(out + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
