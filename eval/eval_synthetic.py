#!/usr/bin/env python3
"""Synthetic ground-truth evaluation of the counting logic.

Runs :func:`people_flow.metrics.evaluate_track_log` over the synthetic
track-log fixture (``tests/fixtures/synthetic_tracks.json``) and writes
``eval_synthetic_results.json``.

This measures whether the counting logic is correct on known crossings.
It does NOT measure detection or tracking on real footage — no labelled
video exists in this repo, so count accuracy and ID-switch rate on real
footage remain unmeasured. See EVALUATION.md.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "eval" else HERE
sys.path.insert(0, str(ROOT))

from people_flow.metrics import counting_metrics, evaluate_track_log  # noqa: E402
from people_flow.synthetic import load_fixture  # noqa: E402


def main() -> dict:
    fixture = load_fixture(ROOT / "tests" / "fixtures" / "synthetic_tracks.json")
    frames = [
        [(t["track_id"], t["cy"]) for t in frame]
        for frame in fixture["frames"]
    ]
    predicted = evaluate_track_log(frames, fixture["top_y"], fixture["bottom_y"])
    result = {
        "evaluation": "synthetic ground-truth fixture",
        "fixture": "tests/fixtures/synthetic_tracks.json",
        "description": fixture["description"],
        "lines": {"top_y": fixture["top_y"], "bottom_y": fixture["bottom_y"]},
        "frames": len(frames),
        "unique_track_ids": predicted["unique_track_ids"],
        "metrics": counting_metrics(
            predicted["in"], predicted["out"],
            fixture["ground_truth"]["in"], fixture["ground_truth"]["out"],
        ),
        "note": (
            "Validates the counting logic only. Detection/tracking on "
            "real footage is not evaluated here: no ground truth exists "
            "for the sample clip."
        ),
    }
    (ROOT / "eval_synthetic_results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
