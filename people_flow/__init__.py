"""People Flow Tracker — tested pipeline.

Extracted from the original ``ObjectTracking.ipynb`` notebook (YOLOv8 +
ByteTrack, two horizontal counting lines, presence heatmap) into an
importable package with unit tests and a synthetic ground-truth evaluation.

The notebook is kept in place as the original exploratory implementation;
this package is the tested, runnable version of the same logic.
"""

from .counting import LineCounter
from .heatmap import Heatmap
from .metrics import counting_metrics, evaluate_track_log

__all__ = ["LineCounter", "Heatmap", "counting_metrics", "evaluate_track_log"]
__version__ = "0.2.0"
