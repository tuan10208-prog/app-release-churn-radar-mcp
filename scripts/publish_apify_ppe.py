#!/usr/bin/env python3
"""Apify Store Pay-Per-Event (PPE) publisher, bundle validator, and 5-app smoke-run gate.

Default mode is ``--dry-run`` (zero external network calls). Passing ``--execute`` pushes
SOURCE_FILES, builds the Actor, configures PPE pricing (``apify-actor-start`` $0.00005
synthetic, ``review_extracted`` $0.0001 primary, ``app_radar_synthesized`` $0.01), runs the
5-app smoke suite requiring >=4/5 apps succeeding with >=1 review each, and only then enables
``isPublic=True`` when ``--make-public`` is specified.
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
from datetime import timedelta
import fnmatch
import json
import os
from pathlib import Path
import sys
import tomllib
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CATEGORIES = ["BUSINESS", "MARKETING", "MCP_SERVERS"]
EXPECTED_REMOTE_URL = "https://mcp.apify.com?tools=aurelia-labs/app-release-churn-radar-mcp"
EXPECTED_SERVER_NAME = "io.github.tuan10208-prog/app-release-churn-radar-mcp"

_IGNORED_DIR_NAMES = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        "snapshots",
        "storage",
        "apify_storage",
        "evidence",
    }
)
_IGNORED_FILE_NAMES = frozenset(
    {
        ".env",
        "COMMERCIAL_VIABILITY_AUDIT.json",
        "WAR_ROOM_SPEC.md",
        "WAR_ROOM_SPEC_*.md",
        "WAR_ROOM_SPEC_app-release-churn-radar-mcp.md",
    }
)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _finds_manual_apify_start_charge(src_dir: Path) -> list[str]:
    """Return any source locations that manually pass 'apify-actor-start' to charge()."""
    violations: list[str] = []
    if not src_dir.is_dir():
        return violations
    for py_file in sorted(src_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            func_name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if func_name not in ("charge", "_charge_before_push"):
                continue
            for arg in list(node.args) + [kw.value for kw in node.keywords]:
                if isinstance(arg, ast.Constant) and arg.value == "apify-actor-start":
                    violations.append(f"{py_file.relative_to(src_dir.parent)}:{node.lineno}")
    return violations


def validate_publish_bundle(root: Path) -> list[str]:
    """Validate all Actor, PPE, Standby MCP, GitHub OIDC, and honesty manifest invariants."""
    errors: list[str] = []

    actor_path = root / ".actor" / "actor.json"
    input_path = root / ".actor" / "input_schema.json"
    output_path = root / ".actor" / "output_schema.json"
    ppe_path = root / ".actor" / "pay_per_event.json"
    example_path = root / ".actor" / "example_run_input.json"
    smoke_path = root / ".actor" / "smoke_apps.json"
    license_path = root / "LICENSE"
    readme_path = root / "README.md"
    server_path = root / "server.json"
    pyproject_path = root / "pyproject.toml"
    dockerfile_path = root / "Dockerfile"
    gitignore_path = root / ".gitignore"
    workflow_candidates = (
        root / ".github" / "workflows" / "publish-mcp.yml",
        root / "templates" / "github-workflows" / "publish-mcp.yml",
    )
    workflow_path = next((p for p in workflow_candidates if p.is_file()), workflow_candidates[0])

    for required in (
        actor_path,
        input_path,
        output_path,
        ppe_path,
        example_path,
        smoke_path,
        license_path,
        readme_path,
        server_path,
        pyproject_path,
        dockerfile_path,
        gitignore_path,
        workflow_path,
    ):
        if not required.is_file():
            errors.append(f"Missing required manifest: {required.relative_to(root)}")
    if errors:
        return errors

    actor_cfg = _load_json(actor_path)
    title = str(actor_cfg.get("title") or "")
    if not title or len(title) > 63:
        errors.append(f"actor.json title must be 1..63 chars (got {len(title)})")
    seo_title = str(actor_cfg.get("seoTitle") or "")
    if not seo_title or len(seo_title) > 60:
        errors.append(f"actor.json seoTitle must be 1..60 chars (got {len(seo_title)})")
    seo_desc = str(actor_cfg.get("seoDescription") or "")
    if not seo_desc or len(seo_desc) > 155 or seo_desc.endswith(("-", ",")):
        errors.append(f"actor.json seoDescription must be 1..155 non-truncated chars (got {len(seo_desc)})")
    if actor_cfg.get("name") != "app-release-churn-radar-mcp":
        errors.append("actor.json name must be 'app-release-churn-radar-mcp'")
    if actor_cfg.get("output") != "./output_schema.json":
        errors.append("actor.json output must be './output_schema.json'")
    if actor_cfg.get("usesStandbyMode") is not True:
        errors.append("actor.json must enable usesStandbyMode=true for Standby MCP")
    if actor_cfg.get("webServerMcpPath") != "/mcp":
        errors.append("actor.json webServerMcpPath must be '/mcp'")
    mem_mb = (actor_cfg.get("defaultRunOptions") or {}).get("memoryMbytes")
    if mem_mb != 256:
        errors.append(f"actor.json defaultRunOptions.memoryMbytes must be 256 (got {mem_mb!r})")

    input_cfg = _load_json(input_path)
    props = input_cfg.get("properties") or {}
    if "apps" not in props or "apps" not in (input_cfg.get("required") or []):
        errors.append("input_schema.json must require 'apps'")

    example_cfg = _load_json(example_path)
    for key in (
        "apps",
        "countries",
        "maxReviewsPerApp",
        "includeChurnRadar",
        "minSamplePerVersion",
        "onlyNewReviews",
        "baselineOnly",
        "monitorKey",
    ):
        if key not in props or props[key].get("default") != example_cfg.get(key):
            errors.append(f"input_schema.json default for {key!r} must equal example_run_input.json")

    ex_max = example_cfg.get("maxReviewsPerApp")
    ex_min_sample = example_cfg.get("minSamplePerVersion")
    if example_cfg.get("includeChurnRadar") is not True:
        errors.append("example_run_input.json must set includeChurnRadar=true for first-run Churn Radar UX")
    if not isinstance(ex_max, int) or not isinstance(ex_min_sample, int) or ex_max < ex_min_sample * 4:
        errors.append(
            f"example_run_input.json maxReviewsPerApp ({ex_max!r}) must be >= 4 * minSamplePerVersion ({ex_min_sample!r})"
        )
    ex_apps = example_cfg.get("apps") or []
    if len(ex_apps) != 1 or ex_apps[0].get("iosAppId") != "324684580" or ex_apps[0].get("googlePlayId") != "com.spotify.music":
        errors.append("example_run_input.json must target Spotify (324684580 + com.spotify.music)")

    smoke_cfg = _load_json(smoke_path)
    smoke_apps = smoke_cfg.get("apps") if isinstance(smoke_cfg, dict) else None
    if not isinstance(smoke_apps, list) or len(smoke_apps) != 5:
        errors.append(".actor/smoke_apps.json must define exactly 5 apps")

    license_text = license_path.read_text(encoding="utf-8")
    if "MIT License" not in license_text or "tuan10208-prog" not in license_text:
        errors.append("LICENSE must be MIT License with Copyright 2026 tuan10208-prog")

    output_cfg = _load_json(output_path)
    if output_cfg.get("actorOutputSchemaVersion") != 1:
        errors.append("output_schema.json must declare actorOutputSchemaVersion=1")
    for prop in ("results", "churnRadarSummaryJson", "churnRadarReport"):
        if prop not in (output_cfg.get("properties") or {}):
            errors.append(f"output_schema.json missing property {prop!r}")

    ppe_cfg = _load_json(ppe_path)
    start_ev = ppe_cfg.get("apify-actor-start") or {}
    if start_ev.get("eventPriceUsd") != 0.00005 or start_ev.get("isOneTimeEvent") is not True:
        errors.append("pay_per_event.json apify-actor-start must have eventPriceUsd=0.00005 and isOneTimeEvent=true")
    rev_ev = ppe_cfg.get("review_extracted") or {}
    if rev_ev.get("eventPriceUsd") != 0.0001 or rev_ev.get("isPrimaryEvent") is not True:
        errors.append("pay_per_event.json review_extracted must have eventPriceUsd=0.0001 and isPrimaryEvent=true")
    rad_ev = ppe_cfg.get("app_radar_synthesized") or {}
    if rad_ev.get("eventPriceUsd") != 0.01 or rad_ev.get("isPrimaryEvent") is not False:
        errors.append("pay_per_event.json app_radar_synthesized must have eventPriceUsd=0.01 and isPrimaryEvent=false")

    manual_start = _finds_manual_apify_start_charge(root / "src")
    if manual_start:
        errors.append(f"src must never manually charge apify-actor-start: {manual_start}")

    readme_text = readme_path.read_text(encoding="utf-8")
    if "ai churn analysis" in readme_text.lower():
        errors.append("README.md must not claim 'AI churn analysis' (deterministic classification only)")
    if "500" not in readme_text:
        errors.append("README.md must honestly disclose the 500-review per-storefront RSS limit")
    if "](LICENSE)" in readme_text:
        errors.append("README.md must use absolute GitHub URL for LICENSE (not relative link)")

    server_cfg = _load_json(server_path)
    pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    if server_cfg.get("name") != EXPECTED_SERVER_NAME:
        errors.append(f"server.json name must be {EXPECTED_SERVER_NAME!r}")
    if len(str(server_cfg.get("description") or "")) > 100:
        errors.append("server.json description exceeds 100 chars")
    if server_cfg.get("version") != (pyproject.get("project") or {}).get("version"):
        errors.append("server.json version must match pyproject.toml project.version")
    remotes = server_cfg.get("remotes") or []
    if {"type": "streamable-http", "url": EXPECTED_REMOTE_URL} not in remotes:
        errors.append(f"server.json remotes must include streamable-http URL {EXPECTED_REMOTE_URL!r}")

    wf_text = workflow_path.read_text(encoding="utf-8")
    for snippet in (
        "id-token: write",
        "mcp-publisher validate server.json",
        "mcp-publisher login github-oidc",
        "mcp-publisher publish server.json",
    ):
        if snippet not in wf_text:
            errors.append(f"publish-mcp.yml missing required step/permission {snippet!r}")

    return errors


def collect_actor_source_files(root: Path) -> list[dict[str, str]]:
    """Collect clean UTF-8 Actor source files for Apify SOURCE_FILES deployment."""
    files: list[dict[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_DIR_NAMES)
        for fname in sorted(filenames):
            if (
                fname in _IGNORED_FILE_NAMES
                or any(fnmatch.fnmatchcase(fname, pat) for pat in _IGNORED_FILE_NAMES if "*" in pat)
                or fname.endswith(".pyc")
            ):
                continue
            full = Path(dirpath) / fname
            rel = full.relative_to(root).as_posix()
            try:
                content = full.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            files.append({"name": rel, "format": "TEXT", "content": content})
    files.sort(key=lambda item: item["name"])
    return files


def build_ppe_pricing_info(
    ppe_manifest: dict[str, Any],
    *,
    effective_at: str | None = None,
    include_synthetic_start: bool = True,
) -> dict[str, Any]:
    """Construct and validate an Apify PAY_PER_EVENT pricingInfos entry."""
    ts = effective_at or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    events: dict[str, dict[str, Any]] = {}
    for event_name, raw_cfg in ppe_manifest.items():
        if not include_synthetic_start and event_name.startswith("apify-"):
            continue
        events[event_name] = {
            "eventTitle": str(raw_cfg["eventTitle"]),
            "eventDescription": str(raw_cfg["eventDescription"]),
            "eventPriceUsd": float(raw_cfg["eventPriceUsd"]),
            "isPrimaryEvent": bool(raw_cfg.get("isPrimaryEvent", False)),
            "isOneTimeEvent": bool(raw_cfg.get("isOneTimeEvent", False)),
        }

    record: dict[str, Any] = {
        "pricingModel": "PAY_PER_EVENT",
        "apifyMarginPercentage": 0.2,
        "createdAt": ts,
        "startedAt": ts,
        "minimalMaxTotalChargeUsd": 0,
        "isPPEPlatformUsagePaidByUser": False,
        "pricingPerEvent": {
            "actorChargeEvents": events,
        },
    }

    try:
        from apify_client._models import UpdateActorRequest

        UpdateActorRequest.model_validate({"pricingInfos": [record]})
    except ImportError:
        pass
    return record


def build_actor_payloads(root: Path, *, categories: list[str] | None = None) -> dict[str, Any]:
    """Assemble validated Apify Actor create/update, PPE, example run, and smoke inputs."""
    actor_cfg = _load_json(root / ".actor" / "actor.json")
    ppe_cfg = _load_json(root / ".actor" / "pay_per_event.json")
    example_input = _load_json(root / ".actor" / "example_run_input.json")
    smoke_input = _load_json(root / ".actor" / "smoke_apps.json")
    ver_num = str(actor_cfg.get("version") or "1.0")
    build_tag = str(actor_cfg.get("buildTag") or "latest")
    run_opts = actor_cfg.get("defaultRunOptions") or {}
    source_files = collect_actor_source_files(root)

    version_spec = {
        "versionNumber": ver_num,
        "sourceType": "SOURCE_FILES",
        "buildTag": build_tag,
        "sourceFiles": source_files,
    }
    pricing_info = build_ppe_pricing_info(ppe_cfg, include_synthetic_start=True)
    return {
        "name": str(actor_cfg["name"]),
        "title": str(actor_cfg["title"]),
        "description": str(actor_cfg["description"]),
        "seo_title": str(actor_cfg["seoTitle"]),
        "seo_description": str(actor_cfg["seoDescription"]),
        "version_number": ver_num,
        "build_tag": build_tag,
        "categories": categories or list(actor_cfg.get("categories") or DEFAULT_CATEGORIES),
        "uses_standby_mode": bool(actor_cfg.get("usesStandbyMode", True)),
        "web_server_mcp_path": str(actor_cfg.get("webServerMcpPath") or "/mcp"),
        "default_run_build": str(run_opts.get("build") or build_tag),
        "default_run_memory_mbytes": int(run_opts.get("memoryMbytes") or 256),
        "default_run_timeout": timedelta(seconds=int(run_opts.get("timeoutSecs") or 600)),
        "example_run_input_body": json.dumps(example_input, indent=2),
        "example_run_input_content_type": "application/json; charset=utf-8",
        "example_input": example_input,
        "smoke_input": smoke_input,
        "versions": [version_spec],
        "pricing_info": pricing_info,
        "ppe_manifest": ppe_cfg,
    }


def _apply_ppe_pricing(actor_client: Any, ppe_manifest: dict[str, Any]) -> list[str]:
    full_pricing = build_ppe_pricing_info(ppe_manifest, include_synthetic_start=True)
    try:
        actor_client.update(pricing_infos=[full_pricing])
        return []
    except Exception as exc:
        msg = str(exc).lower()
        if "cannot-add-apify-events-to-ppe-actor" not in msg and "apify-actor-start" not in msg:
            raise
        custom_only = build_ppe_pricing_info(ppe_manifest, include_synthetic_start=False)
        actor_client.update(pricing_infos=[custom_only])
        return [
            "Platform rejected direct creation of synthetic 'apify-actor-start' via API; "
            "custom events applied cleanly. Confirm 'apify-actor-start' = $0.00005 in Apify Console if needed."
        ]


def publish_actor(
    root: Path,
    *,
    client: Any,
    namespace: str = "aurelia-labs",
    make_public: bool = False,
    categories: list[str] | None = None,
) -> dict[str, Any]:
    """Validate, upload SOURCE_FILES, build, apply PPE pricing, run 5-app smoke gate (>=4/5), and publish."""
    errors = validate_publish_bundle(root)
    if errors:
        raise ValueError("Publish validation failed:\n- " + "\n- ".join(errors))

    payloads = build_actor_payloads(root, categories=categories)
    actor_slug = f"{namespace}/{payloads['name']}"
    actor_client = client.actor(actor_slug)
    existing = actor_client.get()

    common_meta = {
        "title": payloads["title"],
        "description": payloads["description"],
        "seo_title": payloads["seo_title"],
        "seo_description": payloads["seo_description"],
        "categories": payloads["categories"],
        "versions": payloads["versions"],
        "uses_standby_mode": payloads["uses_standby_mode"],
        "web_server_mcp_path": payloads["web_server_mcp_path"],
        "default_run_build": payloads["default_run_build"],
        "default_run_memory_mbytes": payloads["default_run_memory_mbytes"],
        "default_run_timeout": payloads["default_run_timeout"],
        "example_run_input_body": payloads["example_run_input_body"],
        "example_run_input_content_type": payloads["example_run_input_content_type"],
    }

    if existing is None:
        created = client.actors().create(name=payloads["name"], is_public=False, **common_meta)
        actor_id = created["id"]
        actor_client = client.actor(actor_id)
    else:
        actor_id = existing["id"]
        actor_client.update(is_public=bool(existing.get("isPublic", False)), **common_meta)

    build = actor_client.build(version_number=payloads["version_number"], wait_for_finish=300)
    if not build or build.get("status") != "SUCCEEDED":
        raise RuntimeError(f"Actor build did not succeed: {build}")

    warnings = _apply_ppe_pricing(actor_client, payloads["ppe_manifest"])

    run = actor_client.call(
        run_input=payloads["smoke_input"],
        build=payloads["build_tag"],
        memory_mbytes=payloads["default_run_memory_mbytes"],
        max_total_charge_usd=0.05,
    )
    if not run or run.get("status") != "SUCCEEDED":
        raise RuntimeError(f"Pre-public 5-app smoke run failed (must SUCCEED before isPublic): {run}")

    kvs_id = run.get("defaultKeyValueStoreId")
    apps_ok = 0
    if kvs_id:
        rec = client.key_value_store(kvs_id).get_record("CHURN_RADAR_SUMMARY.json")
        raw_val = rec.get("value") if isinstance(rec, dict) else getattr(rec, "value", None)
        summary_doc = json.loads(raw_val) if isinstance(raw_val, str) else raw_val
        if isinstance(summary_doc, dict):
            apps_ok = sum(
                1
                for a in (summary_doc.get("apps") or [])
                if isinstance(a, dict) and a.get("status") == "extracted" and int(a.get("reviews_pushed") or 0) >= 1
            )

    dataset_id = run.get("defaultDatasetId")
    items_page = client.dataset(dataset_id).list_items(limit=200) if dataset_id else None
    items = getattr(items_page, "items", None)
    if items is None and isinstance(items_page, dict):
        items = items_page.get("items", [])
    item_count = len(items or [])

    if apps_ok == 0 and items:
        by_app: dict[str, int] = {}
        for item in items:
            if isinstance(item, dict) and item.get("record_type") == "review":
                k = str(item.get("app_name") or item.get("app_id") or "")
                by_app[k] = by_app.get(k, 0) + 1
        apps_ok = sum(1 for c in by_app.values() if c >= 1)

    if apps_ok < 4 or item_count <= 0:
        raise RuntimeError(
            f"Pre-public smoke gate failed: only {apps_ok}/5 apps succeeded (need >=4/5 with >=1 review); keeping private."
        )

    is_public = bool((existing or {}).get("isPublic", False))
    if make_public:
        updated = actor_client.update(is_public=True)
        is_public = bool(updated.get("isPublic", True)) if isinstance(updated, dict) else True

    return {
        "actor_id": actor_id,
        "actor_slug": actor_slug,
        "build_id": build.get("id"),
        "build_status": build.get("status"),
        "run_id": run.get("id"),
        "run_status": run.get("status"),
        "dataset_id": dataset_id,
        "smoke_apps_passed": apps_ok,
        "dataset_items_checked": item_count,
        "is_public": is_public,
        "warnings": warnings,
    }


def _resolve_token(token_arg: str, auth_json_arg: str) -> str:
    if token_arg.strip():
        return token_arg.strip()
    env_token = (os.environ.get("APIFY_TOKEN") or "").strip()
    if env_token:
        return env_token
    if auth_json_arg.strip():
        auth_data = _load_json(Path(auth_json_arg.strip()))
        tok = str(auth_data.get("token") or "").strip()
        if tok:
            return tok
    raise RuntimeError("Apify API token required via --token, APIFY_TOKEN, or --auth-json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate and publish app-release-churn-radar-mcp to Apify Store with PPE pricing."
    )
    parser.add_argument("--root", default=str(ROOT), help="Workspace root directory")
    parser.add_argument("--namespace", default="aurelia-labs", help="Apify Store namespace/username")
    parser.add_argument("--execute", action="store_true", help="Upload SOURCE_FILES, build, configure PPE, and run smoke test")
    parser.add_argument("--dry-run", action="store_true", help="Validate bundle and print sanitized payloads without network calls")
    parser.add_argument("--make-public", action="store_true", help="Set isPublic=True ONLY after >=4/5 smoke gate passes")
    parser.add_argument("--token", default="", help="Explicit Apify API token (or set APIFY_TOKEN)")
    parser.add_argument("--auth-json", default="", help="Optional explicit path to Apify auth.json")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    errors = validate_publish_bundle(root)
    if errors:
        print(json.dumps({"ok": False, "errors": errors}, indent=2, ensure_ascii=False), file=sys.stderr)
        return 1

    if not args.execute or args.dry_run:
        payloads = build_actor_payloads(root)
        summary = {
            "ok": True,
            "mode": "dry_run",
            "actor_slug": f"{args.namespace}/{payloads['name']}",
            "title": payloads["title"],
            "title_length": len(payloads["title"]),
            "seo_title": payloads["seo_title"],
            "seo_title_length": len(payloads["seo_title"]),
            "seo_description": payloads["seo_description"],
            "seo_description_length": len(payloads["seo_description"]),
            "memory_mbytes": payloads["default_run_memory_mbytes"],
            "uses_standby_mode": payloads["uses_standby_mode"],
            "web_server_mcp_path": payloads["web_server_mcp_path"],
            "source_files_count": len(payloads["versions"][0]["sourceFiles"]),
            "pricing_info": payloads["pricing_info"],
            "example_input": payloads["example_input"],
            "smoke_apps_count": len(payloads["smoke_input"].get("apps") or []),
            "make_public_requested": bool(args.make_public),
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    from apify_client import ApifyClient

    token = _resolve_token(args.token, args.auth_json)
    client = ApifyClient(token=token)
    result = publish_actor(root, client=client, namespace=args.namespace, make_public=args.make_public)
    print(json.dumps({"ok": True, "mode": "executed", **result}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
