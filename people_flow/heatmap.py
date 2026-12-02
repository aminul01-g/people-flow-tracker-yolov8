"""Presence heatmap.

Mirrors the notebook: each detection centre is plotted on a
floating-point canvas, the canvas decays slightly every frame
(``fade_alpha = 0.95``), and the final image is a Gaussian-blurred,
colour-mapped version of the canvas.

Accumulation and decay are pure NumPy so they are unit-testable without
a video; rendering to a colour image needs OpenCV and is isolated in
:meth:`Heatmap.render`.
"""

from __future__ import annotations

import numpy as np


class Heatmap:
    """Accumulate detection centres on a fading canvas.

    Parameters
    ----------
    height, width:
        Canvas size in pixels (matches the video frame size).
    fade_alpha:
        Per-frame decay factor applied to the whole canvas
        (notebook default: 0.95).
    """

    def __init__(self, height: int, width: int, fade_alpha: float = 0.95):
        if height <= 0 or width <= 0:
            raise ValueError("heatmap canvas dimensions must be positive")
        if not 0.0 < fade_alpha <= 1.0:
            raise ValueError("fade_alpha must be in (0, 1]")
        self.height = int(height)
        self.width = int(width)
        self.fade_alpha = float(fade_alpha)
        self.canvas = np.zeros((self.height, self.width), dtype=np.float32)

    def add(self, cx: int, cy: int, radius: int = 8, value: float = 1.0) -> None:
        """Plot one detection centre on the canvas.

        Points outside the canvas are clipped to the nearest valid
        pixel instead of raising, matching the defensive clamping in
        ``eval/eval_cv.py``.

        Note: like the notebook, this uses ``cv2.circle`` with a fixed
        value, so it *sets* the disc to ``value`` rather than adding
        to it — repeated detections at the same spot saturate at
        ``value`` instead of growing without bound. Presence over time
        is expressed by the per-frame decay, not by unbounded growth.
        """
        import cv2

        cx = min(max(int(cx), 0), self.width - 1)
        cy = min(max(int(cy), 0), self.height - 1)
        cv2.circle(self.canvas, (cx, cy), int(radius), float(value), -1)

    def decay(self) -> None:
        """Apply one frame of fading to the whole canvas."""
        self.canvas *= self.fade_alpha

    def render(self) -> np.ndarray:
        """Return the heatmap as a colour (BGR) uint8 image.

        The canvas is clipped to [0, 255], Gaussian-blurred with a
        31x31 kernel and colour-mapped with COLORMAP_JET, as in the
        notebook.
        """
        import cv2

        clipped = np.clip(self.canvas, 0, 255).astype(np.uint8)
        blurred = cv2.GaussianBlur(clipped, (31, 31), 0)
        return cv2.applyColorMap(blurred, cv2.COLORMAP_JET)

    def save(self, path: str) -> str:
        """Render and write the heatmap image to ``path``."""
        import cv2

        cv2.imwrite(path, self.render())
        return path
