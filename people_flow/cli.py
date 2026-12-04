"""Command-line entry point for the people-flow pipeline.

Run on a video::

    python -m people_flow.cli --video people-walking.mp4 --output-dir out/

Run the synthetic ground-truth evaluation instead (no model, no video)::

    python -m people_flow.cli --synthetic-eval
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _synthetic_eval() -> dict:
    from people_flow.metrics import counting_metrics, evaluate_track_log
    from people_flow.synthetic import FRAMES, GROUND_TRUTH, TOP_Y, BOTTOM_Y

    predicted = evaluate_track_log(FRAMES, TOP_Y, BOTTOM_Y)
    result = {
        "evaluation": "synthetic ground-truth fixture",
        "fixture": "people_flow/synthetic.py (frame-by-frame track log, "
        "known crossings; see tests/fixtures/synthetic_tracks.json)",
        "lines": {"top_y": TOP_Y, "bottom_y": BOTTOM_Y},
        "metrics": counting_metrics(
            predicted["in"], predicted["out"],
            GROUND_TRUTH["in"], GROUND_TRUTH["out"],
        ),
        "unique_track_ids": predicted["unique_track_ids"],
        "note": (
            "Validates the counting logic only. It does not validate "
            "detection or tracking on real footage, for which no ground "
            "truth exists in this repo."
        ),
    }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="People Flow Tracker: count IN/OUT crossings in a video."
    )
    parser.add_argument("--video", type=str, default=None,
                        help="Path to the input video file.")
    parser.add_argument("--sample", action="store_true",
                        help="Download the public Roboflow sample clip and run on it.")
    parser.add_argument("--model", type=str, default="yolov8n.pt",
                        help="YOLOv8 weights (default: yolov8n.pt).")
    parser.add_argument("--output-dir", type=str, default="out",
                        help="Directory for annotated_video.avi and heatmap.jpg.")
    parser.add_argument("--top-frac", type=float, default=0.34,
                        help="Top (IN) line as a fraction of frame height.")
    parser.add_argument("--bottom-frac", type=float, default=0.57,
                        help="Bottom (OUT) line as a fraction of frame height.")
    parser.add_argument("--conf", type=float, default=0.5,
                        help="Detection confidence threshold.")
    parser.add_argument("--no-annotated", action="store_true",
                        help="Skip writing the annotated output video.")
    parser.add_argument("--synthetic-eval", action="store_true",
                        help="Run the synthetic ground-truth evaluation (no video).")
    args = parser.parse_args(argv)

    if args.synthetic_eval:
        print(json.dumps(_synthetic_eval(), indent=2))
        return 0

    if args.sample:
        from people_flow.pipeline import SAMPLE_VIDEO_URL, download_sample_video

        video = download_sample_video("sample_people_walking.mp4")
        print(f"sample video: {video} ({SAMPLE_VIDEO_URL})")
    elif args.video:
        video = Path(args.video)
    else:
        parser.error("give --video, --sample, or --synthetic-eval")
        return 2

    from people_flow.pipeline import run_video

    stats = run_video(
        video,
        model_name=args.model,
        output_dir=args.output_dir,
        top_frac=args.top_frac,
        bottom_frac=args.bottom_frac,
        conf=args.conf,
        write_annotated=not args.no_annotated,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
