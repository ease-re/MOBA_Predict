from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from moba_vision.capture import VideoFrameSource
from moba_vision.config import AppConfig, project_root
from moba_vision.pipeline import AnalysisEngine, SessionLogger
from moba_vision.renderer import compose_snapshot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Headless MOBA-Vision analysis for videos")
    parser.add_argument("--video", type=Path, default=project_root() / "assets" / "demo_hok.mp4")
    parser.add_argument("--output", type=Path, default=project_root() / "exports" / "headless")
    parser.add_argument("--roi", nargs=4, type=float, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--horizon", type=float, default=3.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--video-out", action="store_true")
    parser.add_argument("--no-log", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = AppConfig(horizon=args.horizon, target_fps=args.fps, session_logging=not args.no_log)
    if args.roi:
        config.roi = [float(v) for v in args.roi]
    args.output.mkdir(parents=True, exist_ok=True)
    source = VideoFrameSource(args.video, loop=False)
    engine = AnalysisEngine(config)
    logger = SessionLogger(config, enabled=config.session_logging)

    step = max(1, round(source.native_fps / max(1, args.fps)))
    writer = None
    processed = 0
    last = None
    while True:
        ok, frame, timestamp = source.read()
        if not ok or frame is None:
            break
        if source._frame_index % step != 0:
            continue
        last = engine.process(frame, source._frame_index, timestamp)
        logger.log(last)
        if args.video_out:
            canvas = compose_snapshot(last.source_frame, last.annotated_minimap, last.tactical_view)
            if writer is None:
                h, w = canvas.shape[:2]
                writer = cv2.VideoWriter(
                    str(args.output / "analysis_preview.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    float(args.fps),
                    (w, h),
                )
            writer.write(canvas)
        processed += 1
        if args.max_frames and processed >= args.max_frames:
            break

    if last is not None:
        cv2.imwrite(str(args.output / "last_frame.png"), last.source_frame)
        cv2.imwrite(str(args.output / "last_minimap.png"), last.annotated_minimap)
        cv2.imwrite(str(args.output / "last_tactical.png"), last.tactical_view)
        cv2.imwrite(
            str(args.output / "last_snapshot.png"),
            compose_snapshot(last.source_frame, last.annotated_minimap, last.tactical_view),
        )
    if writer is not None:
        writer.release()
    source.release()
    logger.close()
    print(f"processed_frames={processed}")
    print(f"output={args.output}")
    if logger.base_dir:
        print(f"session={logger.base_dir}")


if __name__ == "__main__":
    main()
