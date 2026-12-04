"""Unit tests for the presence heatmap."""

import numpy as np
import pytest

from people_flow.heatmap import Heatmap


def test_add_increases_canvas_total():
    heat = Heatmap(100, 200)
    assert heat.canvas.sum() == 0
    heat.add(50, 50)
    assert heat.canvas.sum() > 0


def test_add_same_point_twice_saturates():
    # cv2.circle sets the disc to `value` rather than adding to it, so
    # a second detection at the same spot does not grow the total —
    # the canvas saturates. This matches the notebook's behaviour.
    heat = Heatmap(100, 200)
    heat.add(50, 50)
    once = heat.canvas.sum()
    heat.add(50, 50)
    assert heat.canvas.sum() == pytest.approx(once)


def test_add_different_point_increases_total():
    heat = Heatmap(100, 200)
    heat.add(50, 50)
    once = heat.canvas.sum()
    heat.add(150, 50)
    assert heat.canvas.sum() > once


def test_decay_reduces_canvas_total():
    heat = Heatmap(100, 200)
    heat.add(50, 50)
    before = heat.canvas.sum()
    heat.decay()
    assert heat.canvas.sum() == pytest.approx(before * 0.95)


def test_decay_to_zero_with_many_frames():
    heat = Heatmap(100, 200)
    heat.add(50, 50)
    for _ in range(500):
        heat.decay()
    assert heat.canvas.sum() == pytest.approx(0.0, abs=1e-3)


def test_add_clips_out_of_bounds_instead_of_crashing():
    heat = Heatmap(100, 200)
    heat.add(-50, -50)
    heat.add(9999, 9999)
    assert heat.canvas.sum() > 0


def test_render_shape_and_dtype():
    heat = Heatmap(100, 200)
    heat.add(50, 50)
    image = heat.render()
    assert image.shape == (100, 200, 3)
    assert image.dtype == np.uint8


def test_render_empty_canvas_is_valid_image():
    heat = Heatmap(50, 80)
    image = heat.render()
    assert image.shape == (50, 80, 3)
    assert image.dtype == np.uint8


def test_invalid_dimensions_rejected():
    with pytest.raises(ValueError):
        Heatmap(0, 100)
    with pytest.raises(ValueError):
        Heatmap(100, -5)
    with pytest.raises(ValueError):
        Heatmap(100, 100, fade_alpha=1.5)
