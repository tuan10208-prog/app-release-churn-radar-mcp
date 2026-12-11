"""Evaluate the classifier on a labeled fixture. Usage: python scripts/eval_classifier.py [fixture.json ...]"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.classifier import UNCLASSIFIED, classify_review  # noqa: E402


def evaluate(cases: list[dict[str, str]]) -> dict[str, object]:
    errors = []
    tp = fp = fn = 0
    for c in cases:
        got = classify_review(c["text"]).category
        exp = c["expected"]
        if got != exp:
            errors.append((c["id"], exp, got, c["text"]))
        if exp != UNCLASSIFIED:
            if got == exp:
                tp += 1
            else:
                fn += 1
        if got != UNCLASSIFIED and got != exp:
            fp += 1
    complaints = sum(1 for c in cases if c["expected"] != UNCLASSIFIED)
    predicted = sum(1 for c in cases if classify_review(c["text"]).category != UNCLASSIFIED)
    return {
        "n": len(cases),
        "accuracy": round(1 - len(errors) / len(cases), 4),
        "complaint_recall": round(tp / complaints, 4) if complaints else None,
        "precision_of_predictions": round(tp / predicted, 4) if predicted else None,
        "errors": errors,
    }


def main(argv: list[str]) -> int:
    paths = [Path(a) for a in argv] or [ROOT / "tests" / "fixtures" / "hand_labeled_reviews.json", ROOT / "tests" / "fixtures" / "heldout_reviews.json"]
    for p in paths:
        res = evaluate(json.loads(p.read_text(encoding="utf-8")))
        print(f"== {p.name}: n={res['n']} accuracy={res['accuracy']} complaint_recall={res['complaint_recall']} precision={res['precision_of_predictions']}")
        for e in res["errors"]:  # type: ignore[union-attr]
            print("  MISS", e)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
