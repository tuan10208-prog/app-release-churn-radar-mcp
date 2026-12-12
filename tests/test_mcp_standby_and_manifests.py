#!/usr/bin/env python3
"""Tests for stdio MCP, Apify Standby Streamable HTTP MCP, and all required Apify/Registry manifests."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import threading
import tomllib
import unittest
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.publish_apify_ppe import (  # noqa: E402
    _IGNORED_FILE_NAMES,
    collect_actor_source_files,
    main as publish_main,
    publish_actor,
    validate_publish_bundle,
)
from src.http_client import StoreHttpClient, TokenBucketRateLimiter  # noqa: E402
from src.main import build_standby_http_server  # noqa: E402
from src.mcp_server import MCP_TIME_BUDGET_SECS, handle_mcp_request, process_line  # noqa: E402


def _make_reader(text: str):
    data = text.encode("utf-8")
    pos = [0]

    def read_fn(n: int) -> bytes:
        out = data[pos[0] : pos[0] + n]
        pos[0] += len(out)
        return out

    return read_fn


def _mock_spotify_client() -> StoreHttpClient:
    def transport(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
        if "itunes.apple.com/lookup" in url:
            return (
                200,
                {},
                _make_reader(json.dumps({"resultCount": 1, "results": [{"trackName": "Spotify", "version": "9.2.6", "averageUserRating": 4.77, "userRatingCount": 43000000}]})),
                lambda: None,
            )
        if "itunes.apple.com" in url and "rss/customerreviews" in url:
            doc = {
                "feed": {
                    "entry": [
                        {
                            "im:rating": {"label": "1"},
                            "im:version": {"label": "9.2.6"},
                            "id": {"label": "ios1"},
                            "title": {"label": "Crash"},
                            "content": {"label": "Crashes every time I open it"},
                            "updated": {"label": "2026-12-10T10:00:00Z"},
                        }
                    ]
                }
            }
            return 200, {}, _make_reader(json.dumps(doc)), lambda: None
        return 404, {}, _make_reader(""), lambda: None

    return StoreHttpClient(rate_limiter=TokenBucketRateLimiter(max_rps=1000.0), transport=transport)


class McpStandbyAndManifestTests(unittest.TestCase):
    def test_all_required_manifests_and_dry_run_publish_exit_0(self) -> None:
        errors = validate_publish_bundle(ROOT)
        self.assertEqual(errors, [], f"Bundle validation errors: {errors}")

        actor_json = json.loads((ROOT / ".actor" / "actor.json").read_text(encoding="utf-8"))
        self.assertEqual(actor_json["title"], "App Store & Google Play Reviews Scraper + Churn Radar MCP")
        self.assertLessEqual(len(actor_json["title"]), 63)
        self.assertEqual(actor_json["seoTitle"], "App Store & Google Play Reviews Scraper | $0.10/1K & MCP")
        self.assertLessEqual(len(actor_json["seoTitle"]), 60)
        self.assertEqual(actor_json["categories"], ["BUSINESS", "MARKETING", "MCP_SERVERS"])
        self.assertLessEqual(len(actor_json["seoDescription"]), 155)
        self.assertTrue(actor_json["seoDescription"].endswith("."))
        self.assertEqual(actor_json["defaultRunOptions"]["memoryMbytes"], 256)
        self.assertTrue(actor_json["usesStandbyMode"])
        self.assertEqual(actor_json["webServerMcpPath"], "/mcp")

        ppe_json = json.loads((ROOT / ".actor" / "pay_per_event.json").read_text(encoding="utf-8"))
        self.assertEqual(ppe_json["review_extracted"]["eventPriceUsd"], 0.0001)

        req_txt = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("apify>=4.3.0,<5", req_txt)

        icon_path = ROOT / "assets" / "icon.png"
        self.assertTrue(icon_path.is_file())
        self.assertTrue(icon_path.read_bytes().startswith(b"\x89PNG"))

        input_schema = json.loads((ROOT / ".actor" / "input_schema.json").read_text(encoding="utf-8"))
        example_input = json.loads((ROOT / ".actor" / "example_run_input.json").read_text(encoding="utf-8"))
        for k, v in example_input.items():
            self.assertEqual(input_schema["properties"][k]["default"], v)
        self.assertTrue(input_schema["properties"]["includeChurnRadar"]["default"])
        self.assertEqual(input_schema["properties"]["maxReviewsPerApp"]["default"], 300)
        self.assertEqual(input_schema["properties"]["maxReviewsPerApp"]["prefill"], 300)
        self.assertEqual(input_schema["properties"]["minSamplePerVersion"]["default"], 30)

        readme_text = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("https://github.com/tuan10208-prog/app-release-churn-radar-mcp/blob/main/LICENSE", readme_text)
        self.assertIn("https://raw.githubusercontent.com/tuan10208-prog/app-release-churn-radar-mcp/main/assets/icon.png", readme_text)
        self.assertIn("$0.10", readme_text)
        self.assertIn("MULTI_TENANT", readme_text)
        self.assertNotIn("](LICENSE)", readme_text)
        self.assertNotIn("](./", readme_text)

        smoke_apps = json.loads((ROOT / ".actor" / "smoke_apps.json").read_text(encoding="utf-8"))
        self.assertEqual(len(smoke_apps["apps"]), 5)

        server_json = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
        pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(server_json["version"], pyproject["project"]["version"])
        self.assertLessEqual(len(server_json["description"]), 100)

        src_names = {f["name"] for f in collect_actor_source_files(ROOT)}
        self.assertTrue(
            ".github/workflows/publish-mcp.yml" in src_names
            or "templates/github-workflows/publish-mcp.yml" in src_names,
            f"Expected workflow manifest in source bundle, got: {sorted(src_names)}",
        )
        self.assertIn("WAR_ROOM_SPEC_*.md", _IGNORED_FILE_NAMES)
        self.assertNotIn("WAR_ROOM_SPEC.md", src_names)
        self.assertNotIn("WAR_ROOM_SPEC_actor3-standby-multitenant-20261212.md", src_names)
        self.assertNotIn("COMMERCIAL_VIABILITY_AUDIT.json", src_names)

        rc = publish_main(["--dry-run"])
        self.assertEqual(rc, 0)

    def test_mcp_stdio_and_error_resilience(self) -> None:
        self.assertEqual(MCP_TIME_BUDGET_SECS, 55.0)
        init = handle_mcp_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        assert init is not None
        self.assertEqual(init["result"]["serverInfo"]["name"], "app-release-churn-radar-mcp")
        self.assertIsNone(handle_mcp_request({"jsonrpc": "2.0", "method": "notifications/initialized"}))

        tools_list = handle_mcp_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert tools_list is not None
        names = [t["name"] for t in tools_list["result"]["tools"]]
        self.assertEqual(names, ["extract_app_reviews_and_churn_radar", "inspect_app_store_metadata"])

        bad_json = json.loads(process_line("{not-json") or "{}")
        self.assertEqual(bad_json["error"]["code"], -32700)

        bad_args = handle_mcp_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "extract_app_reviews_and_churn_radar", "arguments": {"apps": []}},
            }
        )
        assert bad_args is not None
        self.assertEqual(bad_args["error"]["code"], -32602)

        client = _mock_spotify_client()
        ok_call = handle_mcp_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "extract_app_reviews_and_churn_radar",
                    "arguments": {"apps": [{"name": "Spotify", "iosAppId": "324684580"}], "includeChurnRadar": True},
                },
            },
            client=client,
        )
        assert ok_call is not None
        self.assertFalse(ok_call["result"]["isError"])
        payload = json.loads(ok_call["result"]["content"][0]["text"])
        self.assertEqual(payload["apps"][0]["reviews"][0]["category"], "crash_freeze")
        self.assertEqual(payload["apps"][0]["churn_radar"]["radar_status"], "insufficient_sample")

        # Real subprocess stdio roundtrip: invalid JSON line followed by tools/list
        proc = subprocess.run(
            [sys.executable, "-m", "src.mcp_server"],
            input="bad_json\n" + json.dumps({"jsonrpc": "2.0", "id": 9, "method": "tools/list"}) + "\n",
            text=True,
            capture_output=True,
            cwd=str(ROOT),
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0)
        lines = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0]["error"]["code"], -32700)
        self.assertEqual(lines[1]["id"], 9)

    def test_standby_http_readiness_probe_and_mcp_endpoint(self) -> None:
        class _DummyActor:
            pass

        srv = build_standby_http_server(_DummyActor(), host="127.0.0.1", port=0, client=_mock_spotify_client())
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            # 1. Apify readiness probe header on GET /
            req_probe = urllib.request.Request(
                f"http://127.0.0.1:{port}/",
                headers={"x-apify-container-server-readiness-probe": "1"},
            )
            with urllib.request.urlopen(req_probe, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.read().decode("utf-8"), "ok")

            # 2. POST /mcp notification -> 202
            req_notif = urllib.request.Request(
                f"http://127.0.0.1:{port}/mcp",
                data=json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_notif, timeout=5) as resp:
                self.assertEqual(resp.status, 202)

            # 3. POST /mcp tools/call -> 200 JSON-RPC result
            req_call = urllib.request.Request(
                f"http://127.0.0.1:{port}/mcp",
                data=json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 77,
                        "method": "tools/call",
                        "params": {
                            "name": "inspect_app_store_metadata",
                            "arguments": {"app": {"name": "Spotify", "iosAppId": "324684580"}},
                        },
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_call, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                rpc_out = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(rpc_out["id"], 77)
                meta_payload = json.loads(rpc_out["result"]["content"][0]["text"])
                self.assertEqual(meta_payload["app_name"], "Spotify")
                self.assertEqual(meta_payload["store_metadata"]["ios"]["current_version"], "9.2.6")
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=5.0)

    def test_publish_actor_5_app_smoke_gate_4_of_5(self) -> None:
        class _FakeKvsClient:
            def __init__(self, apps_summary: list[dict[str, object]]) -> None:
                self._apps = apps_summary

            def get_record(self, key: str) -> dict[str, object]:
                return {"value": json.dumps({"apps": self._apps})}

        class _FakeDatasetClient:
            def __init__(self, items: list[dict[str, object]]) -> None:
                self._items = items

            def list_items(self, limit: int = 200) -> object:
                return type("Page", (), {"items": self._items[:limit]})()

        class _FakeActorClient:
            def __init__(self, state: dict[str, object]) -> None:
                self.state = state

            def get(self):
                return None

            def update(self, **kwargs):
                self.state["updates"].append(kwargs)
                if "is_public" in kwargs:
                    self.state["is_public"] = kwargs["is_public"]
                return {"id": "act-3", "isPublic": self.state["is_public"]}

            def build(self, **kwargs):
                return {"id": "bld-3", "status": "SUCCEEDED"}

            def call(self, **kwargs):
                return {"id": "run-3", "status": "SUCCEEDED", "defaultDatasetId": "ds-3", "defaultKeyValueStoreId": "kvs-3"}

        class _FakeActorsCol:
            def __init__(self, state: dict[str, object]) -> None:
                self.state = state

            def create(self, **kwargs):
                self.state["created"] = kwargs
                return {"id": "act-3", "isPublic": False}

        class _FakeClient:
            def __init__(self, passed_count: int) -> None:
                self.state: dict[str, object] = {"updates": [], "is_public": False, "created": None}
                self._apps = [
                    {"app_name": f"App{i}", "status": "extracted" if i < passed_count else "error", "reviews_pushed": 5 if i < passed_count else 0}
                    for i in range(5)
                ]
                self._items = [{"record_type": "review", "app_name": f"App{i}"} for i in range(passed_count)]

            def actor(self, _slug):
                return _FakeActorClient(self.state)

            def actors(self):
                return _FakeActorsCol(self.state)

            def dataset(self, _ds):
                return _FakeDatasetClient(self._items)

            def key_value_store(self, _kvs):
                return _FakeKvsClient(self._apps)

        # 4/5 passed -> allowed to publish public
        ok_client = _FakeClient(4)
        res = publish_actor(ROOT, client=ok_client, make_public=True)
        self.assertTrue(res["is_public"])
        self.assertEqual(res["smoke_apps_passed"], 4)

        # 3/5 passed -> blocked from becoming public!
        fail_client = _FakeClient(3)
        with self.assertRaises(RuntimeError):
            publish_actor(ROOT, client=fail_client, make_public=True)
        self.assertFalse(any(u.get("is_public") is True for u in fail_client.state["updates"]))  # type: ignore[attr-defined]


if __name__ == "__main__":
    unittest.main()
