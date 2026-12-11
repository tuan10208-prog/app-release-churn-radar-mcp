#!/usr/bin/env python3
"""Live 5-app smoke test against iOS App Store + Google Play public endpoints.

Verifies the War-Room >=4/5 smoke gate (each passing app >=1 PII-scrubbed review).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.http_client import StoreHttpClient  # noqa: E402
from src.radar import extract_app_reviews, synthesize_app_churn_radar  # noqa: E402

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
AUTHOR_KEYS = {"author", "author_name", "author_id", "author_uri", "user_name", "user_id"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-file", default=str(ROOT / ".actor" / "smoke_apps.json"))
    ap.add_argument("--out", default=str(ROOT / "evidence" / "smoke_live.json"))
    args = ap.parse_args()

    cfg = json.loads(Path(args.smoke_file).read_text(encoding="utf-8"))
    apps = cfg.get("apps") or []
    countries = cfg.get("countries") or ["us"]
    max_reviews = int(cfg.get("maxReviewsPerApp") or 20)
    min_sample = int(cfg.get("minSamplePerVersion") or 30)

    client = StoreHttpClient()
    t_all = time.monotonic()
    rows = []

    for app in apps:
        t0 = time.monotonic()
        res = extract_app_reviews(
            client,
            app,
            countries=countries,
            max_reviews_per_app=max_reviews,
        )
        elapsed = time.monotonic() - t0
        blob = json.dumps(res.reviews, ensure_ascii=False)
        author_leaks = sum(1 for r in res.reviews if AUTHOR_KEYS.intersection(r.keys()))
        radar = synthesize_app_churn_radar(res, min_sample_per_version=min_sample) if res.reviews else None

        ios_cnt = sum(1 for r in res.reviews if r.get("platform") == "ios")
        gp_cnt = sum(1 for r in res.reviews if r.get("platform") == "android")
        rows.append(
            {
                "app_name": res.app_name,
                "status": res.status,
                "reviews_count": len(res.reviews),
                "ios_reviews": ios_cnt,
                "android_reviews": gp_cnt,
                "classified_ratio": res.classified_ratio,
                "radar_status": radar["radar_status"] if radar else "skipped",
                "email_leaks": len(EMAIL_RE.findall(blob)),
                "author_leaks": author_leaks,
                "error": res.error,
                "elapsed_s": round(elapsed, 2),
            }
        )
        print(
            f"{res.app_name:14s} status={res.status:10s} reviews={len(res.reviews):2d} "
            f"(ios={ios_cnt:2d}, gp={gp_cnt:2d}) classified={res.classified_ratio:.2f} {elapsed:.2f}s",
            flush=True,
        )

    passed = sum(1 for r in rows if r["status"] == "extracted" and r["reviews_count"] >= 1)
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "apps_tested": len(rows),
        "apps_passed": passed,
        "gate_passed_4_of_5": passed >= 4,
        "total_email_leaks": sum(r["email_leaks"] for r in rows),
        "total_author_leaks": sum(r["author_leaks"] for r in rows),
        "total_elapsed_s": round(time.monotonic() - t_all, 2),
        "rows": rows,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if (passed >= 4 and report["total_email_leaks"] == 0 and report["total_author_leaks"] == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
