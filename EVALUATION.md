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

---

# Tested pipeline — 2026-12-02

The notebook logic was extracted into the importable `people_flow` package
(`people_flow/counting.py`, `heatmap.py`, `metrics.py`, `pipeline.py`,
`cli.py`) with unit tests and a synthetic ground-truth evaluation.
The original notebook is kept in place; the package is the tested version
of the same logic.

## Unit tests — 29 passed, 0 failed

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -v
```

Result (2026-12-02, Python 3.12, opencv 5.1.0, pytest 9.2.0):
**29 passed in 1.10s.** Coverage: line-crossing counting (IN downward
through the top line, OUT upward through the bottom line, the once-only
per-ID guard, re-count after a lost ID re-enters, crossings that count
as neither, boundary equality, invalid line order), heatmap accumulation
/ decay / rendering, the counting metrics, and the synthetic evaluation
end to end.

One behaviour the tests pin down, because it surprised us: the heatmap
does not accumulate without bound. Like the notebook, it uses
`cv2.circle` with a fixed value, so repeated detections at the same
spot saturate at that value; presence over time is expressed by the
0.95 per-frame decay, not by growth. The test asserts saturation
rather than growth.

## Synthetic ground-truth evaluation — exact match

No labelled video exists for this project, so count accuracy on real
footage still cannot be measured. What is measured instead is whether
the counting logic is correct, on a frame-by-frame track log where
every crossing is known by construction
(`tests/fixtures/synthetic_tracks.json`, generated from
`people_flow/synthetic.py`): 10 frames, 7 track IDs, lines at the
notebook's positions (top 367, bottom 614 on a 1080p frame), covering
a clean IN, a clean OUT, a double crossing while visible (counted
once), a person staying between the lines, a disappearance and
re-entry (counted again — the documented re-entry behaviour), a
bottom-line downward crossing (neither), and a top-line upward
crossing (neither).

```bash
python eval/eval_synthetic.py
```

Result (`eval_synthetic_results.json`, 2026-12-02):

| Measure | Value |
|---|---:|
| Predicted IN / OUT | 4 / 1 |
| Ground-truth IN / OUT | 4 / 1 |
| IN absolute error | 0 |
| OUT absolute error | 0 |
| Total absolute error | 0 |
| Exact match | true |

**What this does and does not prove.** It proves the counting logic
— including the once-only guard and the lost-ID reset — behaves as
documented on known inputs. It does **not** validate detection or
tracking on real footage: a synthetic track log has no detector, no
occlusions, and no ID switches. Count accuracy and ID-switch rate on
real footage remain unmeasured until someone hand-counts crossings
(or annotates per-frame counts) for the sample clip or another video.

## Differences from the 2026-11-26 smoke test

`eval/eval_cv.py` placed its lines at 40%/60% of the frame height and
had no once-only guard, so its 11 IN / 7 OUT counts are **not directly
comparable** to this package's counts. The package uses the notebook's
line fractions (top 0.34, bottom 0.57 of height) and the notebook's
once-only guard. The smoke-test numbers above are kept as-is for the
script that produced them.

## Pipeline runtime run — 2026-12-02

The new package was run end to end on the same clip
(`python -m people_flow.cli --sample --output-dir out/`,
`yolov8n` + ByteTrack, conf 0.5, lines at 0.34/0.57, once-only guard):

| Measure | Value |
|---|---:|
| Frames processed | 341 |
| Detections | 6,912 |
| Unique track IDs | 75 |
| IN crossings | 6 |
| OUT crossings | 8 |
| Elapsed time | 81.39 s |
| Throughput | 4.19 fps |

Detections (6,912) and unique track IDs (75) match the 2026-11-26
run exactly, confirming the detector/tracker path is unchanged. The
crossing counts differ (6/8 vs 11/7) because of the line positions
and the once-only guard, as expected. Throughput is hardware-dependent:
4.19 fps on the 1.5-shared-CPU machine used here, vs 24.29 fps on the
machine used in 2026. These are runtime numbers, not accuracy — the
clip still has no ground truth.
