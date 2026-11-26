#!/usr/bin/env python3
"""End-to-end smoke test of the people-flow-tracker pipeline on the public sample video.

Measures runtime behaviour (frames, tracks, crossing counts, FPS) and writes
committed-style artifacts. No ground truth exists for this clip, so accuracy
and ID-switch rate are deliberately NOT reported.
"""
import json, time, urllib.request
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "eval" else HERE
VIDEO_URL = "https://media.roboflow.com/supervision/video-examples/people-walking.mp4"
video = ROOT / "sample_people_walking.mp4"
if not video.exists():
    urllib.request.urlretrieve(VIDEO_URL, video)

cap = cv2.VideoCapture(str(video))
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps_source = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
y_top, y_bottom = int(0.4 * h), int(0.6 * h)

model = YOLO("yolov8n.pt")
prev_y, detections, ids_seen = {}, 0, set()
ins = outs = 0
heat = np.zeros((h, w), dtype=np.float32)
start = time.time()
processed = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    processed += 1
    results = model.track(frame, persist=True, classes=[0], conf=0.5,
                          tracker="bytetrack.yaml", verbose=False)
    boxes = results[0].boxes
    if boxes is not None and len(boxes) > 0:
        xywh = boxes.xywh.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(xywh)
        for (x, y, bw, bh), tid in zip(xywh, ids):
            detections += 1
            cy = float(y)
            cx = int(x)
            cv2.circle(heat, (min(max(cx, 0), w - 1), min(max(int(cy), 0), h - 1)),
                       max(2, int(bw / 4)), 1.0, -1)
            if tid is not None:
                ids_seen.add(int(tid))
                if tid in prev_y:
                    if prev_y[tid] < y_top and cy > y_top:
                        ins += 1
                    if prev_y[tid] > y_bottom and cy < y_bottom:
                        outs += 1
                prev_y[tid] = cy
    heat *= 0.95

elapsed = time.time() - start
cap.release()
heat_norm = cv2.normalize(heat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
cv2.imwrite(str(ROOT / "sample_heatmap.jpg"), cv2.applyColorMap(heat_norm, cv2.COLORMAP_JET))

result = {
    "source": VIDEO_URL,
    "model": "yolov8n + ByteTrack (classes=[0], conf=0.5)",
    "video": {"width": w, "height": h, "source_fps": round(float(fps_source), 2),
              "metadata_frames": total_frames},
    "processed_frames": processed,
    "detections": detections,
    "unique_track_ids": len(ids_seen),
    "line_crossings": {"in": ins, "out": outs},
    "elapsed_seconds": round(elapsed, 2),
    "throughput_fps": round(processed / elapsed, 2) if elapsed else None,
    "artifacts": ["sample_heatmap.jpg"],
    "evaluation_status": "runtime smoke test only; no ground truth, so count accuracy and ID-switch rate are not measured",
}
(ROOT / "eval_results.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
