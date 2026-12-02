"""Unit tests for the counting metrics and the track-log evaluator."""

from people_flow.metrics import counting_metrics, evaluate_track_log
from people_flow.synthetic import FRAMES, GROUND_TRUTH, TOP_Y, BOTTOM_Y


def test_exact_match_reports_zero_error():
    result = counting_metrics(4, 1, 4, 1)
    assert result == {
        "predicted": {"in": 4, "out": 1},
        "ground_truth": {"in": 4, "out": 1},
        "in_abs_error": 0,
        "out_abs_error": 0,
        "total_abs_error": 0,
        "exact_match": True,
    }


def test_off_by_one_reports_error_of_one():
    result = counting_metrics(3, 1, 4, 1)
    assert result["in_abs_error"] == 1
    assert result["out_abs_error"] == 0
    assert result["total_abs_error"] == 1
    assert result["exact_match"] is False


def test_overcount_and_undercount_both_count():
    result = counting_metrics(5, 0, 4, 1)
    assert result["in_abs_error"] == 1
    assert result["out_abs_error"] == 1
    assert result["total_abs_error"] == 2


def test_evaluate_track_log_counts_unique_ids():
    result = evaluate_track_log(FRAMES, TOP_Y, BOTTOM_Y)
    assert result["unique_track_ids"] == 7


def test_evaluate_track_log_on_empty_log():
    result = evaluate_track_log([], TOP_Y, BOTTOM_Y)
    assert result == {"in": 0, "out": 0, "unique_track_ids": 0}
