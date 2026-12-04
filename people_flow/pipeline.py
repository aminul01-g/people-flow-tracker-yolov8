"""End-to-end video pipeline: YOLOv8 detection + ByteTrack + counting.

This is the notebook's frame loop (cells 5-10) as a function. The heavy
dependencies (``ultralytics``, ``cv2``) are imported lazily inside
:func:`run_video`, so importing :mod:`people_flow` never requires a
model or a GPU.

Line positions default to the notebook's fractions of the frame height
(top 367/1080 ≈ 0.34, bottom 614/1080 ≈ 0.57). The earlier
``eval/eval_cv.py`` used 0.40/0.60 and no once-only guard, so its
11 IN / 7 OUT counts are not directly comparable to this pipeline's
counts — the guard and the line positions both changed the result.
"""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path

SAMPLE_VIDEO_URL = (
    "https://media.roboflow.com/supervision/video-examples/people-walking.mp4"
)


def download_sample_video(dest: str | Path) -> Path:
    """Download the public Roboflow sample clip used by the notebook."""
    dest = Path(dest)
    if not dest.exists():
        urllib.request.urlretrieve(SAMPLE_VIDEO_URL, dest)
    return dest


def run_video(
    video_path: str | Path,
    model_name: str = "yolov8n.pt",
    output_dir: str | Path = ".",
    top_frac: float = 0.34,
    bottom_frac: float = 0.57,
    conf: float = 0.5,
    write_annotated: bool = True,
) -> dict:
    """Run detection, tracking, counting and heatmap on a video file.

    Parameters
    ----------
    video_path:
        Path to the input video.
    model_name:
        YOLOv8 weights (``yolov8n.pt`` is downloaded on first use;
        the notebook used ``yolov8x.pt`` for its first pass).
    output_dir:
        Where ``annotated_video.avi`` and ``heatmap.jpg`` are written.
    top_frac, bottom_frac:
        Counting-line positions as fractions of the frame height.
    conf:
        Detection confidence threshold.
    write_annotated:
        Write the annotated output video (disable for a faster run).

    Returns a stats dict with the same shape as ``eval_results.json``:
    frames processed, detections, unique track IDs, IN/OUT crossings,
    elapsed time and throughput. These are runtime numbers, not
    accuracy — there is no ground truth for real footage in this repo.
    """
    import cv2
    import numpy as np
    from ultralytics import YOLO

    from .counting import LineCounter
    from .heatmap import Heatmap

    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"could not open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    top_y = int(top_frac * height)
    bottom_y = int(bottom_frac * height)
    counter = LineCounter(top_y, bottom_y)
    heatmap = Heatmap(height, width)
    model = YOLO(model_name)

    writer = None
    if write_annotated:
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(
            str(output_dir / "annotated_video.avi"),
            fourcc,
            source_fps or 25.0,
            (width, height),
        )

    detections = 0
    ids_seen: set[int] = set()
    processed = 0
    start = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        processed += 1
        results = model.track(
            frame, persist=True, classes=[0], conf=conf,
            tracker="bytetrack.yaml", verbose=False,
        )
        boxes = results[0].boxes
        present: set[int] = set()
        if boxes is not None and len(boxes) > 0:
            xywh = boxes.xywh.cpu().numpy()
            ids = (
                boxes.id.cpu().numpy().astype(int)
                if boxes.id is not None
                else [None] * len(xywh)
            )
            for (x, y, _bw, _bh), tid in zip(xywh, ids):
                detections += 1
                cx, cy = int(x), int(y)
                heatmap.add(cx, cy, radius=max(2, int(_bw / 4)))
                if tid is not None:
                    tid = int(tid)
                    ids_seen.add(tid)
                    present.add(tid)
                    counter.update(tid, float(cy))
                    if write_annotated:
                        color = (0, 255, 0) if counter._state.get(tid) == "in" \
                            else (0, 0, 255) if counter._state.get(tid) == "out" \
                            else (255, 255, 255)
                        cv2.putText(frame, f"ID: {tid}", (cx - 20, cy - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        counter.forget(present)
        heatmap.decay()
        if writer is not None:
            cv2.line(frame, (0, top_y), (width, top_y), (255, 0, 0), 2)
            cv2.line(frame, (0, bottom_y), (width, bottom_y), (0, 0, 255), 2)
            cv2.putText(frame, f"IN: {counter.in_count}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"OUT: {counter.out_count}", (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            writer.write(frame)

    elapsed = time.time() - start
    cap.release()
    if writer is not None:
        writer.release()
    heatmap_path = output_dir / "heatmap.jpg"
    heatmap.save(str(heatmap_path))

    return {
        "source": str(video_path),
        "model": f"{model_name} + ByteTrack (classes=[0], conf={conf})",
        "video": {
            "width": width,
            "height": height,
            "source_fps": round(float(source_fps), 2),
            "metadata_frames": total_frames,
        },
        "processed_frames": processed,
        "detections": detections,
        "unique_track_ids": len(ids_seen),
        "line_crossings": dict(counter.counts),
        "elapsed_seconds": round(elapsed, 2),
        "throughput_fps": round(processed / elapsed, 2) if elapsed else None,
        "artifacts": ["annotated_video.avi", "heatmap.jpg"]
        if write_annotated else ["heatmap.jpg"],
        "evaluation_status": (
            "runtime only; no ground truth for real footage, so count "
            "accuracy and ID-switch rate are not measured"
        ),
    }
