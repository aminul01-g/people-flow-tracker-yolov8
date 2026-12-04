# 🧠 People Flow Detection with Object Tracking & Heatmap Visualization

## 🎥 Video Example
[people-walking.mp4](https://media.roboflow.com/supervision/video-examples/people-walking.mp4)

---

## 🔮 Objective
Build an intelligent computer vision system that:
- Tracks people in a video
- Counts how many entered or exited based on crossing virtual lines
- Generates a heatmap of presence/movement intensity

---

## 📊 Project Overview
| Component | Description |
|----------|-------------|
| **Model** | YOLOv8x (or yolov8n for faster inference) |
| **Tracking** | ByteTrack (via `model.track(...)`) |
| **Counting Method** | Two horizontal lines drawn in the frame |
| **Line Logic** |
  - If a person crosses **top line downward** → Count as `IN`
  - If a person crosses **bottom line upward** → Count as `OUT` |
| **Heatmap** | Accumulate center points of bounding boxes across all frames |

---

## 📆 Requirements
Install dependencies in Colab:
```bash
!pip install -q ultralytics opencv-python tqdm
```

---

## 🔢 Logic Summary

### ✈️ Detection
- YOLOv8 detects `person` class only (class id = 0)
- Each person is tracked with a unique ID (via ByteTrack)

### ⏱️ Tracking & Counting
- Maintain previous y-coordinate for each ID
- Compare current vs. previous position against the line to determine IN/OUT

### 🔍 Heatmap
- Each detected center `(cx, cy)` is plotted on a floating-point canvas
- Canvas decays slightly each frame using `fade_alpha = 0.95`
- Final heatmap created using Gaussian blur + color mapping

---

## 📹 Output
- `annotated_video_tracked.avi`: Video with:
  - Bounding boxes
  - Person IDs
  - IN/OUT counters
  - Color-coded lines
  - Live heatmap overlay

- `final_heatmap.jpg`: Still image showing areas of high presence

---

## 📄 Deliverables
- Google Colab Python notebook (`.ipynb`)
- Output video and image
- This README

---

## Reproduce

```bash
git clone https://github.com/aminul01-g/people-flow-tracker-yolov8.git
cd people-flow-tracker-yolov8
pip install ultralytics opencv-python tqdm
```

Open `ObjectTracking.ipynb` (locally or in Colab), point it at a video, and run all cells. Committed outputs: `annotated_video_tracked.avi`, `heatmap_output.mp4`, `final_heatmap(1).jpg`.

## Evaluation status

Count accuracy and ID-switch rate are not measured in this notebook yet; results are qualitative. Evaluating against a labelled clip would be the most useful next step.

## Tested pipeline (new)

The notebook logic is also available as a tested package, `people_flow/`
(counting, heatmap, metrics, video pipeline, CLI). The original notebook
is kept as-is; the package is the runnable, tested version of it.

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -v          # 29 tests, all passing (2026-12-02)
python -m people_flow.cli --synthetic-eval   # synthetic ground-truth eval
python -m people_flow.cli --sample --output-dir out/  # run on the sample clip
```

**Measured 2026-12-02:** 29 pytest tests pass. Synthetic ground-truth
evaluation (a 10-frame track log with known crossings, IN = 4, OUT = 1):
predicted 4 IN / 1 OUT — exact match, total absolute error 0. The new
package was also run end to end on the sample clip: 341 frames, 6,912
detections, 75 track IDs, 6 IN / 8 OUT crossings, 4.19 fps on the
machine used (throughput is hardware-dependent). That validates the
counting logic only; count accuracy and ID-switch rate on real footage
are still unmeasured, because no labelled video exists. Full details,
including what the fixture does and does not prove, are in
[EVALUATION.md](EVALUATION.md).

## 🚀 Optional Enhancements
- Use trajectory lines for smoother movement trails
- Save per-frame statistics (IN/OUT timeline)
- Add GUI slider to view progression

---

## 🚀 Credits
Developed using [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), OpenCV, and Python ❤️

---

## 🎨 Screenshot (Optional)
Add a sample frame here to show what the result looks like.

---

## 🔗 How to Run (Colab)
1. Open Colab notebook
2. Upload your own video or use the Roboflow sample
3. Run all cells
4. Download final `.mp4` and `.jpg` files

Happy Coding!

## Evaluation

Runtime benchmark and honest limitations are in [EVALUATION.md](EVALUATION.md).
