#!/usr/bin/env python3
"""Tests for deterministic 7-class complaint classification, hand-labeled benchmark, and PII scrubbing."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.classifier import CATEGORIES, UNCLASSIFIED, classify_review  # noqa: E402
from src.security import scrub_pii_text, strip_author_pii  # noqa: E402

FIXTURE_PATH = ROOT / "tests" / "fixtures" / "hand_labeled_reviews.json"
MAX_ALLOWED_ERROR_RATE = 0.05  # Matches README (<= 5.0% error rate) on the 72-case builder fixture ONLY
MIN_COMPLAINT_RECALL = 0.90  # held-out + blind sets (README 'Classifier accuracy')
MIN_PRECISION = 0.95
MIN_ACCURACY = 0.93


class ClassifierAndPiiTests(unittest.TestCase):
    def test_hand_labeled_benchmark_meets_readme_accuracy_threshold(self) -> None:
        cases = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(cases), 60, "Fixture must contain >= 60 hand-labeled reviews")

        # Ensure all 7 classes, negations, and non-English cases are represented.
        expected_labels = {c["expected"] for c in cases}
        for cat in CATEGORIES:
            self.assertIn(cat, expected_labels)
        self.assertIn(UNCLASSIFIED, expected_labels)

        errors = []
        for item in cases:
            res = classify_review(item["text"])
            if res.category != item["expected"]:
                errors.append((item["id"], item["expected"], res.category, item["text"]))

        error_rate = len(errors) / len(cases)
        self.assertLessEqual(
            error_rate,
            MAX_ALLOWED_ERROR_RATE,
            f"Classifier error rate {error_rate:.2%} exceeded {MAX_ALLOWED_ERROR_RATE:.2%}: {errors}",
        )

    def test_heldout_and_blind_sets_meet_documented_recall_and_precision(self) -> None:
        """Separate fixtures from the 72-case set: README documents these exact floors (see 'Classifier accuracy')."""
        from scripts.eval_classifier import evaluate

        for name, min_recall, min_precision, min_accuracy in (
            ("heldout_reviews.json", MIN_COMPLAINT_RECALL, MIN_PRECISION, MIN_ACCURACY),
            ("blind_reviews.json", MIN_COMPLAINT_RECALL, MIN_PRECISION, MIN_ACCURACY),
        ):
            cases = json.loads((ROOT / "tests" / "fixtures" / name).read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(cases), 40, name)
            res = evaluate(cases)
            self.assertGreaterEqual(res["complaint_recall"], min_recall, f"{name}: {res['errors']}")
            self.assertGreaterEqual(res["precision_of_predictions"], min_precision, f"{name}: {res['errors']}")
            self.assertGreaterEqual(res["accuracy"], min_accuracy, f"{name}: {res['errors']}")

    def test_known_paraphrases_from_audit_are_classified(self) -> None:
        self.assertEqual(classify_review("Battery drains so fast now").category, "perf_battery")
        self.assertEqual(classify_review("The app is slow").category, "perf_battery")
        self.assertEqual(classify_review("My playlists disappeared after syncing").category, "sync_data")
        # 'remove ads' is an ads complaint, not a removed-feature complaint.
        self.assertEqual(classify_review("REMOVE ADS!!!").category, "ads_ux")
        # Praise / negation next to the same vocabulary must stay unclassified.
        for text in ("Not slow at all, very fast.", "Battery usage is excellent.", "Never lost any data, syncs great."):
            self.assertEqual(classify_review(text).category, UNCLASSIFIED, text)

    def test_remove_ad_variants_route_to_ads_ux_not_feature_removal(self) -> None:
        for text in (
            "Requesting you to remove that horror advertisement",
            "Please remove these annoying commercials",
            "Remove this pop-up ad right now",
            "Get rid of those constant video ads",
        ):
            res = classify_review(text)
            self.assertEqual(res.category, "ads_ux", text)
            self.assertNotIn("feature_removal", res.categories, text)
        self.assertEqual(classify_review("They removed the sleep timer").category, "feature_removal")

    def test_resolved_past_tense_and_five_star_praise_guards(self) -> None:
        for text in (
            "Used to crash constantly, now fixed and never crashes.",
            "Used to crash, now fixed",
            "Fixed the crash",
            "The crash bug is now fixed",
            "App is now fine",
            "(AS OF DECEMBER 9TH, THE APP IS NOW FINE) i find it frustrating that you have to get a subscription",
            "I love Spotify! Regular version has too many ads, but premium is great.",
        ):
            self.assertEqual(classify_review(text).category, UNCLASSIFIED, text)

        # 5-star reviews (rating=5) represent zero churn intent and never trigger churn complaints
        self.assertEqual(
            classify_review("I love Spotify so much! Regular Spotify has way too many ads!", rating=5).category,
            UNCLASSIFIED,
        )
        self.assertEqual(
            classify_review(
                "The songs are free unlike Apple Music you have to buy a subscription to use it.",
                rating=5,
            ).category,
            UNCLASSIFIED,
        )
        # Active contrastive regressions after a past fix must still classify accurately
        self.assertEqual(
            classify_review("Used to crash, but now battery drain is awful").category,
            "perf_battery",
        )
        self.assertEqual(
            classify_review("UPDATE: Fixed the crash, but now login is broken").category,
            "auth_login",
        )

    def test_real_world_low_star_complaints_adds_billing_and_verification(self) -> None:
        # 'adds' misspelling without matching verb 'adds a feature' or negated 'without adds'
        for text in (
            "Paying subscription and getting adds? Pirating is for free and without adds!",
            "getting adds",
            "too many adds",
            "full of adds",
            "annoying adds",
        ):
            self.assertEqual(classify_review(text).category, "ads_ux", text)
        for text in (
            "This update adds a great new sleep timer feature.",
            "Completely free and without adds!",
        ):
            self.assertEqual(classify_review(text).category, UNCLASSIFIED, text)

        # Billing & paywall complaints
        for text in (
            "can't buy subscription",
            "cannot buy subscription",
            "FIX UR EASYPAISA METHOD I CANT BUY SUBSCRIPTION THROUGH EASY PAISA IT SHOWS AN ERROR. card payments have started to errors aswell",
            "payment error when trying to renew",
            "card payment declined every time",
            "everything is a premium feature, greedy corporation",
            "You have to get a subscription to listen to your favorite songs",
            "Everything useful is behind a paywall",
        ):
            self.assertEqual(classify_review(text).category, "billing_paywall", text)
        self.assertEqual(classify_review("You don't have to get a subscription").category, UNCLASSIFIED)

        # Human verification & captcha auth complaints
        for text in (
            "human verification",
            "garbage app. stuck with human verification because the images shown don't even show what it asks.",
            "stuck on verification",
            "stuck in endless captcha",
            "can't pass the captcha",
        ):
            self.assertEqual(classify_review(text).category, "auth_login", text)
        self.assertEqual(classify_review("No captcha required to sign in").category, UNCLASSIFIED)

    def test_negation_and_contrastive_clauses(self) -> None:
        self.assertEqual(classify_review("No crash at all after update!").category, UNCLASSIFIED)
        self.assertEqual(classify_review("Never freezes and zero ads.").category, UNCLASSIFIED)

        contrast = classify_review("No ads at all, but it crashes whenever I open settings.")
        self.assertEqual(contrast.category, "crash_freeze")
        self.assertNotIn("ads_ux", contrast.categories)

    def test_non_english_falls_back_to_unclassified(self) -> None:
        for text in (
            "Ứng dụng hay bị crash khi mở nhạc",
            "Muchos ads y crash siempre",
            "Não funciona depois do update",
            "Stürzt ab und Werbung",
        ):
            res = classify_review(text)
            self.assertEqual(res.category, UNCLASSIFIED, text)
            self.assertFalse(res.is_english, text)

    def test_pii_scrubbing_preserves_versions_and_prices(self) -> None:
        raw = (
            "v9.1.90.2270 broke login! Paid $9.99. Email me at alice.smith@example.com or "
            "call +1 415-555-0199 / 0912345678 or https://linkedin.com/in/alice-smith"
        )
        cleaned = scrub_pii_text(raw)
        self.assertNotIn("alice.smith@example.com", cleaned)
        self.assertNotIn("415-555-0199", cleaned)
        self.assertNotIn("0912345678", cleaned)
        self.assertNotIn("linkedin.com/in/", cleaned)
        self.assertIn("[REDACTED_EMAIL]", cleaned)
        self.assertIn("[REDACTED_PHONE]", cleaned)
        self.assertIn("[REDACTED_PROFILE]", cleaned)
        self.assertIn("9.1.90.2270", cleaned)
        self.assertIn("$9.99", cleaned)

        stripped = strip_author_pii(
            {
                "review_id": "r1",
                "author": "Alice",
                "author_name": "Alice",
                "author_id": "12345",
                "user_id": "u1",
                "text": "Clean text",
            }
        )
        self.assertEqual(set(stripped.keys()), {"review_id", "text"})


if __name__ == "__main__":
    unittest.main()
