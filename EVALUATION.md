# Runtime evaluation — people-flow-tracker-yolov8

Executed on **2026-11-26** on the public Roboflow `people-walking.mp4` sample clip.
Script: [`eval/eval_cv.py`](eval/eval_cv.py) · Raw output: [`eval_results.json`](eval_results.json)

## What was actually measured

The detection/tracking/heatmap pipeline was run end to end on a 341-frame,
1920×1080, 25 fps clip using `yolov8n` + ByteTrack (`person` class, conf 0.5):

| Measure | Value |
|---|---:|
| Frames processed | 341 |
| Detections | 6,912 |
| Unique track IDs | 75 |
| IN crossings (top line) | 11 |
| OUT crossings (bottom line) | 7 |
| Elapsed time | 14.04 s |
| Throughput | 24.29 fps (CPU) |

A generated movement heatmap is committed as [`sample_heatmap.jpg`](sample_heatmap.jpg).

## What is deliberately NOT claimed

This clip has no ground-truth annotations, so **count accuracy and ID-switch rate
were not measured**. The crossing numbers above demonstrate that the counting
logic executes; they are not a correctness result. The demo video linked in the
original README is the same third-party Roboflow sample, not footage captured by
the author.

## Reproduce

```bash
python -m pip install ultralytics opencv-python numpy
python eval/eval_cv.py
```

The script downloads the sample clip and `yolov8n.pt` on first run, then writes
`eval_results.json` and `sample_heatmap.jpg`.
