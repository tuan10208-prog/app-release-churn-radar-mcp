<p align="center">
  <img src="https://raw.githubusercontent.com/tuan10208-prog/app-release-churn-radar-mcp/main/assets/icon.png" alt="App Store & Google Play Reviews Scraper + Churn Radar MCP icon" width="96" height="96" />
</p>

# App Store & Google Play Reviews Scraper + Churn Radar MCP (`aurelia-labs/app-release-churn-radar-mcp`)

Extract **PII-scrubbed iOS App Store & Google Play reviews** (`$0.10 / 1K` reviews on Apify cloud, or **100% free locally** via MIT stdio/CLI), tag English complaints deterministically across **7 regression categories**, compare star ratings across **`app_version` releases**, and stream incremental review deltas (`onlyNewReviews`) — pure HTTP (`<= 256MB` RAM, zero browser) with **stdio + Multi-Tenant Apify Standby MCP** support.

[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-tuan10208-prog-app-release-churn-radar-mcp-25fac989/badge.svg)](https://www.tensorblock.co/mcp/servers/github-tuan10208-prog-app-release-churn-radar-mcp-25fac989)

---

## What This Actor Actually Does (Honest Scope & Limitations)

- **No LLM / No Hype:** Reviews are tagged by a **deterministic Python regex + clause-negation rule engine** (`src/classifier.py`), **not** generative inference. It never fabricates summaries, never runs external LLMs, and stays cleanly inside a `256 MB` container.
- **iOS App Store (`itunes.apple.com`):**
  - Verifies app existence via `itunes.apple.com/lookup` (`resultCount == 0` -> `app_not_found`, **$0.00 charged**).
  - Fetches `customerreviews` RSS JSON sorted by `mostrecent` across up to **10 pages (`<= 500` reviews per country storefront)**; Apple hard-caps RSS at 10 pages (HTTP 400 on page 11), and the `countries` parameter is capped at **10 storefronts** (default `["us"]`).
  - Normalizes `feed.entry` cleanly across `list`, single `dict`, or `None`.
- **Google Play (`play.google.com`):**
  - Always fetches `GET /store/apps/details?id=<pkg>&hl=en&gl=us` first with `CONSENT` cookies and `consent.google.com` redirect tracking (`404` -> `app_not_found`, **$0.00 charged**).
  - Parses SSR `AF_initDataCallback` `ds:5` (app metadata & 1-to-5 star histogram) and `ds:10` (initial SSR reviews).
  - Executes `batchexecute` `oCPfdb` in `1-null` format (`1 POST Newest` + `1 POST star=1` + `1 POST star=2`) behind a per-host **Token Bucket (`<= 1.5 req/s`)**. Many Google Play reviews omit `app_version`; only reviews with an explicit `app_version` enter version comparisons.
  - **Zero-Charge Circuit Breaker:** If **both** Layer 1 (`ds:5`/`ds:10`) and Layer 2 (`oCPfdb`) deviate from the expected schema on a `200 OK` page, the Actor aborts immediately with **`upstream_schema_changed`**, performs **zero charges**, and writes **zero KV records**.
- **Deterministic 7-Class Classifier (`classified_ratio` + Accuracy Bound):**
  - Categories: `crash_freeze`, `auth_login`, `billing_paywall`, `ads_ux`, `perf_battery`, `sync_data`, `feature_removal`.
  - **English-only with negation handling:** Negated clauses (`"no crash"`, `"never freezes"`, `"ad-free"`) do **not** trigger false complaints, and non-English reviews fall back to `unclassified`. Every app summary and radar output reports `classified_ratio`.
  - See **[Classifier accuracy — what the numbers do and do not mean](#classifier-accuracy--what-the-numbers-do-and-do-not-mean)** below. Short version: it is a conservative phrase-level rule engine; on real store reviews it labels only a **minority** of them (most reviews are short sentiment like "Great app" with no complaint to classify).
- **Version Churn Radar (`minSamplePerVersion` Gate):**
  - Compares average ratings and low-star (`<= 2`) rates across `app_version` buckets on the same platform.
  - **Unbiased sample only.** Google Play reviews fetched through the server-side `star=1` / `star=2` filters over-represent low ratings by construction and the filtered share differs per version, so they are **never** used in `avg_rating`, `low_star_rate`, the `minSamplePerVersion` count or the regression flag. Only unfiltered, recency-ordered reviews (iOS `mostrecent` RSS, Google Play `Newest` + SSR) enter those statistics (`rating_sample.policy = unfiltered_recent_reviews_only`; the number of excluded reviews is reported in `rating_sample.star_filtered_reviews_excluded`). Star-filtered reviews are still delivered and classified as complaint evidence, and a `maxReviewsPerApp` cap drops them before it drops any Newest review. A regression test proves that mixing arbitrary amounts of star-filtered reviews never changes `regression_detected`.
  - `regression_detected` is a **simple threshold flag** (`avg_rating_delta <= -0.25` or `low_star_rate_delta >= +0.10`) on a sample of >= 30 reviews per version. It is a prompt to look, not a statistical test; small samples are noisy.
  - **`app_radar_synthesized` ($0.01) is billed ONLY when each compared version has `>= 30` reviews** (configurable via `minSamplePerVersion`). Below that threshold, the radar returns **`insufficient_sample`** and charges **$0.00**.
- **PII Stripping & Delta Snapshots (`app-churn-snapshots`):**
  - Never emits author names, reviewer IDs, or profile URIs; scrubs email addresses and phone numbers from review text and developer replies.
  - `onlyNewReviews` & `baselineOnly` persist delivered `review_uid`s in the named Key-Value Store **`app-churn-snapshots`**. Runs with **0 new reviews** or **`baselineOnly: true`** incur **$0.00** event charges.

---

## Classifier accuracy — what the numbers do and do not mean

All fixtures were written by the builder of this Actor (no third-party annotators), so treat every number as an **optimistic upper bound**. Re-run them with `python scripts/eval_classifier.py`.

| Fixture | n | Notes | Result |
|---|---:|---|---|
| `hand_labeled_reviews.json` | 72 | The rules were developed against this set. Enforced error rate `<= 5.0%`. | 1/72 wrong (98.6% accuracy) |
| `heldout_reviews.json` | 62 | Written after an external audit found low recall. **Before** the v0.2 pattern extension: 54% accuracy, **33% complaint recall**, 100% precision. After: dev set for the extension (so also optimistic). | 100% accuracy |
| `blind_reviews.json` | 40 | Written before the v0.2 extension and not used to debug it, but the author knew its phrasing, so it is not independent. Before: 50% accuracy / 31% recall. After: | 97.5% accuracy, 96.6% complaint recall, 100% precision (1 known miss: `Everything I saved is gone after logging back in.`) |

Tests enforce floors on the held-out and blind sets (`complaint recall >= 90%`, `precision >= 95%`, `accuracy >= 93%`).

**Live reality check (Spotify, 200 recent reviews iOS + Android, 2026-12-11):** `classified_ratio` was **8.5%** overall and **~21% of 1–2★ reviews**. Real reviews are dominated by non-English text, emoji and one-line sentiment ("worst app", "👎"), which this engine deliberately leaves `unclassified` instead of guessing. Expect a low `classified_ratio` (roughly 5–25% depending on the app) and use it as the honest coverage indicator; do not read category counts as a full complaint census.

---

## Pay-Per-Event (PPE) Pricing — `$0.10 / 1K` Reviews (Optional Cloud Hosting)

> **Free MIT Local Edition vs. Optional Cloud:** Running locally via **stdio MCP** (`python -m src.mcp_server`) or **local CLI** (`python -m src.main`) is **100% free and open-source under the [MIT License](https://github.com/tuan10208-prog/app-release-churn-radar-mcp/blob/main/LICENSE)**. Hosted Apify Store execution bills per event as follows (`$0.10 / 1,000` reviews):

| Event | Price (USD) | Role | When Billed |
|---|---:|---|---|
| `apify-actor-start` | `$0.00005` | Synthetic (platform) | Charged once on run start by Apify (never manually charged in code). |
| `review_extracted` | `$0.0001` (`$0.10 / 1K`) | **Primary Event** | Charged per PII-scrubbed review pushed to dataset or delivered via Standby MCP (`0` on `app_not_found`, `onlyNewReviews` with `0` new, `baselineOnly`, or `upstream_schema_changed`). |
| `app_radar_synthesized` | `$0.01` | Secondary Event | Charged per app version-comparison radar pushed ONLY when `includeChurnRadar=true` and each compared version has `>= minSamplePerVersion` (default `30`) reviews. |

---

## 1-Click MCP & Local Setup

### Local JSON-RPC 2.0 Stdio MCP (`src/mcp_server.py`) — Free (MIT)

```json
{
  "mcpServers": {
    "app-release-churn-radar": {
      "command": "python",
      "args": ["-m", "src.mcp_server"]
    }
  }
}
```

### Local CLI — Free (MIT, 0 credits)

```bash
python -m src.main --ios 324684580 --gp com.spotify.music --max-reviews 20
```

### Remote Streamable HTTP MCP (Multi-Tenant Apify Standby `/mcp`)

The hosted `/mcp` server runs in **stateless `MULTI_TENANT` Standby mode (`256 MB` RAM)**:

- **Stateless & Isolated Per Caller:** Every `tools/call` executes without reading or mutating Actor KV stores. In `MULTI_TENANT` mode (`ChargingManager.is_multi_tenant == True`), caller budgets are isolated by `X-Actor-Request-ID` on the Apify platform rather than sharing a run-wide `_spent` / `_max_total` cap across tenants.
- **Charge-Before-Deliver & Idempotency:** For the paid tool `extract_app_reviews_and_churn_radar`, the request **must** carry `X-Actor-Request-ID` (Apify injects it). Without it, the server refuses up-front with `missing_request_id`; if Standby runs on Apify without PPE configured, it fails closed with `billing_misconfigured`. Reviews (`$0.0001` / `$0.10 per 1K`) and radars (`$0.01`) are charged with per-session idempotency keys (`{request_id}:{event}:{seq}`) **before** response delivery, never holding locks across network calls and never manually charging `apify-*` events.
- **Bounded Concurrency & `O(1)` Control Plane:** `GET /health` (exposing `billing_ready`, `billing_required`, `required`, and `tenancy`), `initialize`, `ping`, and `tools/list` are `O(1)` with zero upstream calls. Concurrent `tools/call` execution is bounded (`BoundedSemaphore(8)`), returning HTTP `503` with `Retry-After: 2` (and zero charges) when all slots are busy.
- **Free Metadata Tool & Local Dev:** `inspect_app_store_metadata` is always free (`$0.00`). Local dev / stdio / CLI runs without Apify PPE remain free and do not require `X-Actor-Request-ID`.

- **Direct Multi-Tenant Standby Endpoint:** `https://aurelia-labs--app-release-churn-radar-mcp.apify.actor/mcp`
- **Managed Apify MCP Gateway:** `https://mcp.apify.com?tools=aurelia-labs/app-release-churn-radar-mcp`

```json
{
  "mcpServers": {
    "apify-app-release-churn-radar": {
      "url": "https://aurelia-labs--app-release-churn-radar-mcp.apify.actor/mcp"
    }
  }
}
```

---

## Ready-to-Import n8n Automation Template (12h Release 1–2★ Churn Alert)

Import [`templates/n8n/app-release-1star-churn-radar-alert.n8n.json`](https://github.com/tuan10208-prog/app-release-churn-radar-mcp/blob/main/templates/n8n/app-release-1star-churn-radar-alert.n8n.json) directly into **n8n** (`Workflows -> Import from File`), set `APIFY_API_TOKEN` and `SLACK_WEBHOOK_URL`, and receive incremental (`onlyNewReviews: true`) 1–2★ regression alerts across both iOS App Store and Google Play.
