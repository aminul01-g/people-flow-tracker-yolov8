"""Unit tests for the line-crossing counter.

The scenarios mirror the notebook's counting rules: top line downward
is IN, bottom line upward is OUT, each ID counts at most once per
direction while visible, and a lost ID's state is dropped.
"""

import pytest

from people_flow.counting import LineCounter

TOP_Y, BOTTOM_Y = 367, 614


def test_in_crossing_top_line_downward():
    counter = LineCounter(TOP_Y, BOTTOM_Y)
    assert counter.update(1, 100) is None
    assert counter.update(1, 380) == "in"
    assert counter.counts == {"in": 1, "out": 0}


def test_out_crossing_bottom_line_upward():
    counter = LineCounter(TOP_Y, BOTTOM_Y)
    assert counter.update(2, 900) is None
    assert counter.update(2, 600) == "out"
    assert counter.counts == {"in": 0, "out": 1}


def test_once_only_guard_no_double_count():
    # Crosses the top line downward twice while staying visible:
    # counted once, as in the notebook's id_states guard.
    counter = LineCounter(TOP_Y, BOTTOM_Y)
    for cy in (100, 380, 450, 300, 200, 380, 450):
        counter.update(3, cy)
    assert counter.counts == {"in": 1, "out": 0}


def test_crossing_bottom_downward_counts_neither():
    counter = LineCounter(TOP_Y, BOTTOM_Y)
    for cy in (500, 550, 620, 700):
        assert counter.update(6, cy) is None
    assert counter.counts == {"in": 0, "out": 0}


def test_crossing_top_upward_counts_neither():
    counter = LineCounter(TOP_Y, BOTTOM_Y)
    for cy in (500, 450, 400, 350, 300):
        assert counter.update(7, cy) is None
    assert counter.counts == {"in": 0, "out": 0}


def test_no_count_while_between_lines():
    counter = LineCounter(TOP_Y, BOTTOM_Y)
    for cy in (450, 500, 550, 500, 450):
        assert counter.update(4, cy) is None
    assert counter.counts == {"in": 0, "out": 0}


def test_first_observation_never_counts():
    # A track first seen already past a line has no previous position.
    counter = LineCounter(TOP_Y, BOTTOM_Y)
    assert counter.update(1, 500) is None
    assert counter.counts == {"in": 0, "out": 0}


def test_ids_are_independent():
    counter = LineCounter(TOP_Y, BOTTOM_Y)
    counter.update(1, 100)
    counter.update(2, 900)
    counter.update(1, 380)
    counter.update(2, 600)
    assert counter.counts == {"in": 1, "out": 1}


def test_lost_id_state_reset_allows_recount():
    # Notebook behaviour: an ID that disappears loses its state, so
    # re-entering and crossing again counts again.
    counter = LineCounter(TOP_Y, BOTTOM_Y)
    counter.update(5, 100)
    counter.update(5, 380)
    assert counter.counts["in"] == 1
    counter.forget(present_ids=set())  # ID disappears for several frames
    counter.update(5, 150)
    counter.update(5, 380)
    assert counter.counts["in"] == 2


def test_forget_keeps_present_ids():
    counter = LineCounter(TOP_Y, BOTTOM_Y)
    counter.update(1, 100)
    counter.update(1, 380)
    counter.forget(present_ids={1})
    assert counter.counts == {"in": 1, "out": 0}
    # Still counted once: state survived because the ID stayed present.
    counter.update(1, 200)
    counter.update(1, 380)
    assert counter.counts == {"in": 1, "out": 0}


def test_boundary_crossing_is_inclusive():
    # Notebook uses cy >= top_y / cy <= bottom_y.
    counter = LineCounter(TOP_Y, BOTTOM_Y)
    counter.update(1, 366)
    assert counter.update(1, 367) == "in"
    counter = LineCounter(TOP_Y, BOTTOM_Y)
    counter.update(2, 615)
    assert counter.update(2, 614) == "out"


def test_invalid_line_order_rejected():
    with pytest.raises(ValueError):
        LineCounter(614, 367)
    with pytest.raises(ValueError):
        LineCounter(500, 500)
