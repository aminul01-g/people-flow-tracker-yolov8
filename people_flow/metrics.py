"""Evaluation metrics for the counting logic.

These are deliberately small and explicit: the counting task has two
numbers (IN and OUT), so the metric is the absolute error on each plus
whether the run matched the ground truth exactly. No accuracy percentage
is reported here, because a percentage over two small counts would
overstate what was measured.
"""

from __future__ import annotations

from .counting import LineCounter


def counting_metrics(
    pred_in: int, pred_out: int, true_in: int, true_out: int
) -> dict:
    """Compare predicted IN/OUT counts against ground truth.

    Returns per-direction absolute errors, the total absolute error,
    and whether the prediction matched exactly.
    """
    in_error = abs(int(pred_in) - int(true_in))
    out_error = abs(int(pred_out) - int(true_out))
    return {
        "predicted": {"in": int(pred_in), "out": int(pred_out)},
        "ground_truth": {"in": int(true_in), "out": int(true_out)},
        "in_abs_error": in_error,
        "out_abs_error": out_error,
        "total_abs_error": in_error + out_error,
        "exact_match": in_error == 0 and out_error == 0,
    }


def evaluate_track_log(frames, top_y: float, bottom_y: float) -> dict:
    """Run a :class:`LineCounter` over a frame-by-frame track log.

    Parameters
    ----------
    frames:
        Iterable of frames; each frame is an iterable of
        ``(track_id, cy)`` pairs, in frame order.
    top_y, bottom_y:
        Line positions in pixels (same units as ``cy``).

    Returns the predicted counts plus the number of unique track IDs
    seen. ``forget`` is called every frame, matching the notebook's
    lost-ID cleanup.
    """
    counter = LineCounter(top_y, bottom_y)
    unique_ids: set[int] = set()
    for frame in frames:
        present = set()
        for track_id, cy in frame:
            present.add(track_id)
            unique_ids.add(track_id)
            counter.update(track_id, cy)
        counter.forget(present)
    result = dict(counter.counts)
    result["unique_track_ids"] = len(unique_ids)
    return result
