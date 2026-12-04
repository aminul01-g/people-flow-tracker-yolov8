"""Line-crossing counting.

This is the counting logic from ``ObjectTracking.ipynb`` (cells 7-10),
extracted verbatim in behaviour:

* Two horizontal lines: a top line and a bottom line.
* A tracked person crossing the **top line downward** counts as ``IN``.
* A tracked person crossing the **bottom line upward** counts as ``OUT``.
* Each track ID is counted **at most once per direction** while it stays
  visible (the notebook's ``id_states`` guard).
* When an ID disappears from the frame its state is dropped (the
  notebook's lost-ID cleanup), so a person who leaves and re-enters can
  be counted again. That is a known limitation of this counting scheme,
  documented here rather than hidden: re-entry after a track loss is
  indistinguishable from a new person.

Crossing the bottom line downward, or the top line upward, counts as
neither IN nor OUT.
"""

from __future__ import annotations


class LineCounter:
    """Count IN/OUT crossings of two horizontal lines by tracked IDs.

    Parameters
    ----------
    top_y:
        y-coordinate of the top (IN) line, in pixels.
    bottom_y:
        y-coordinate of the bottom (OUT) line, in pixels.
        Must be greater than ``top_y``.
    """

    def __init__(self, top_y: float, bottom_y: float):
        if bottom_y <= top_y:
            raise ValueError(
                f"bottom_y ({bottom_y}) must be greater than top_y ({top_y})"
            )
        self.top_y = float(top_y)
        self.bottom_y = float(bottom_y)
        self._prev_y: dict[int, float] = {}
        self._state: dict[int, str] = {}
        self.in_count = 0
        self.out_count = 0

    def update(self, track_id: int, cy: float) -> str | None:
        """Feed one centre-y observation for a track ID.

        Returns ``"in"`` or ``"out"`` when this observation completes a
        counted crossing, otherwise ``None``.
        """
        cy = float(cy)
        result: str | None = None
        if track_id in self._prev_y:
            prev_y = self._prev_y[track_id]
            if prev_y < self.top_y and cy >= self.top_y:
                if self._state.get(track_id) != "in":
                    self.in_count += 1
                    self._state[track_id] = "in"
                    result = "in"
            elif prev_y > self.bottom_y and cy <= self.bottom_y:
                if self._state.get(track_id) != "out":
                    self.out_count += 1
                    self._state[track_id] = "out"
                    result = "out"
        self._prev_y[track_id] = cy
        return result

    def forget(self, present_ids) -> None:
        """Drop state for IDs not present in the current frame.

        Mirrors the notebook's lost-ID cleanup: a track that disappears
        loses both its previous position and its counted state, so if
        the same ID re-appears later it can be counted again.
        """
        present = set(present_ids)
        for tid in list(self._prev_y):
            if tid not in present:
                del self._prev_y[tid]
                self._state.pop(tid, None)

    @property
    def counts(self) -> dict[str, int]:
        return {"in": self.in_count, "out": self.out_count}

    @property
    def seen_ids(self) -> set[int]:
        """IDs currently tracked (seen in the most recent frame)."""
        return set(self._prev_y)
