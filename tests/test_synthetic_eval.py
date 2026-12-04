"""End-to-end test of the synthetic ground-truth evaluation.

The fixture's ground truth (IN = 4, OUT = 1) was worked out by hand
from the seven scenarios in ``people_flow/synthetic.py``. This test
pins the pipeline's counting behaviour to that ground truth: if the
counter's semantics change, this test fails and the fixture's
documentation must be updated with it — never silently.
"""

import json
from pathlib import Path

from people_flow.metrics import counting_metrics, evaluate_track_log
from people_flow.synthetic import FRAMES, GROUND_TRUTH, TOP_Y, BOTTOM_Y

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "synthetic_tracks.json"


def test_fixture_file_matches_the_module():
    fixture = json.loads(FIXTURE_PATH.read_text())
    assert fixture["ground_truth"] == GROUND_TRUTH
    assert fixture["top_y"] == TOP_Y
    assert fixture["bottom_y"] == BOTTOM_Y
    assert len(fixture["frames"]) == len(FRAMES) == 10


def test_synthetic_evaluation_matches_ground_truth_exactly():
    predicted = evaluate_track_log(FRAMES, TOP_Y, BOTTOM_Y)
    result = counting_metrics(
        predicted["in"], predicted["out"],
        GROUND_TRUTH["in"], GROUND_TRUTH["out"],
    )
    assert result["exact_match"] is True
    assert result["total_abs_error"] == 0
    assert result["predicted"] == {"in": 4, "out": 1}


def test_synthetic_evaluation_from_the_json_fixture():
    fixture = json.loads(FIXTURE_PATH.read_text())
    frames = [
        [(t["track_id"], t["cy"]) for t in frame]
        for frame in fixture["frames"]
    ]
    predicted = evaluate_track_log(frames, fixture["top_y"], fixture["bottom_y"])
    assert predicted["in"] == fixture["ground_truth"]["in"] == 4
    assert predicted["out"] == fixture["ground_truth"]["out"] == 1
