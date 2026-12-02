"""Synthetic ground-truth fixture for the counting logic.

No labelled video exists for this project, so count accuracy cannot be
measured on real footage yet. This fixture measures the next best thing:
whether the counting logic itself is correct, on a frame-by-frame track
log where every crossing is known by construction.

The fixture is a list of frames; each frame is a list of
``(track_id, cy)`` pairs (centre-y in pixels, frame height 1080, lines
at the notebook's positions: top 367, bottom 614). The ground truth was
worked out by hand from the scenarios below — see the comments, and
``tests/test_synthetic_eval.py`` which re-derives it.

Scenarios
---------
* ID 1 — walks down through the top line once: IN = 1.
* ID 2 — walks up through the bottom line once: OUT = 1.
* ID 3 — crosses the top line downward twice while staying visible:
  the once-only guard counts it once: IN = 1.
* ID 4 — stays between the lines the whole time: 0.
* ID 5 — crosses the top line downward, disappears for three frames
  (its state is dropped, as in the notebook), re-enters above the top
  line and crosses downward again: IN = 2. This documents the
  re-entry behaviour of the notebook's counting scheme.
* ID 6 — crosses the bottom line downward: neither IN nor OUT, 0.
* ID 7 — crosses the top line upward: neither IN nor OUT, 0.

Ground truth: IN = 4, OUT = 1.
"""

from __future__ import annotations

import json
from pathlib import Path

FRAME_HEIGHT = 1080
TOP_Y = 367
BOTTOM_Y = 614

# frames[frame_index] = list of (track_id, cy)
FRAMES: list[list[tuple[int, int]]] = [
    # f0
    [(1, 100), (2, 900), (3, 100), (4, 450), (5, 100), (6, 500), (7, 500)],
    # f1
    [(1, 200), (2, 800), (3, 200), (4, 500), (5, 200), (6, 550), (7, 450)],
    # f2 — ID 3 crosses top downward (IN); ID 5 crosses top downward (IN)
    [(1, 300), (2, 700), (3, 380), (4, 550), (5, 380), (6, 620), (7, 400)],
    # f3 — ID 1 crosses top downward (IN); ID 2 crosses bottom upward (OUT)
    [(1, 380), (2, 600), (3, 450), (4, 500), (5, 450), (6, 700), (7, 350)],
    # f4 — ID 5 absent (state dropped)
    [(1, 450), (2, 500), (3, 300), (4, 450), (6, 700), (7, 300)],
    # f5
    [(1, 450), (2, 400), (3, 200), (4, 450), (6, 700), (7, 300)],
    # f6 — ID 3 crosses top downward again while visible: NOT re-counted
    [(1, 450), (2, 400), (3, 380), (4, 450), (6, 700), (7, 300)],
    # f7 — ID 5 re-enters above the top line
    [(1, 450), (2, 400), (3, 450), (4, 450), (5, 150), (6, 700), (7, 300)],
    # f8
    [(5, 250)],
    # f9 — ID 5 crosses top downward again after re-entry: IN
    [(5, 380)],
]

GROUND_TRUTH = {"in": 4, "out": 1}


def fixture_dict() -> dict:
    """Return the fixture as a plain dict (JSON-serialisable)."""
    return {
        "description": (
            "Synthetic frame-by-frame track log with known crossings. "
            "Validates the counting logic only — it does not validate "
            "detection or tracking on real footage."
        ),
        "frame_height": FRAME_HEIGHT,
        "top_y": TOP_Y,
        "bottom_y": BOTTOM_Y,
        "frames": [
            [{"track_id": tid, "cy": cy} for tid, cy in frame]
            for frame in FRAMES
        ],
        "ground_truth": dict(GROUND_TRUTH),
    }


def write_fixture(path: str | Path) -> Path:
    """Write the fixture JSON to ``path`` and return it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fixture_dict(), indent=2))
    return path


def load_fixture(path: str | Path) -> dict:
    """Load a fixture JSON file as written by :func:`write_fixture`."""
    return json.loads(Path(path).read_text())
