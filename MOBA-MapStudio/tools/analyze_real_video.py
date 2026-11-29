from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from moba_vision.capture import VideoFrameSource
from moba_vision.config import AppConfig
from moba_vision.pipeline import AnalysisEngine, SessionLogger
from moba_vision.renderer import compose_snapshot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze a real MOBA recording with calibrated minimap settings")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--horizon", type=float, default=3.0)
    parser.add_argument("--video-out", action="store_true")
    parser.add_argument("--no-log", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = AppConfig(horizon=args.horizon, target_fps=args.fps, session_logging=not args.no_log)
    source = VideoFrameSource(args.video, loop=False)
    engine = AnalysisEngine(config)
    logger = SessionLogger(config, enabled=config.session_logging)

    if args.start > 0:
        source.capture.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000.0)
        source._frame_index = int(round(args.start * source.native_fps))

    step = max(1, round(source.native_fps / max(1, args.fps)))
    duration_frames = int(args.duration * source.native_fps) if args.duration > 0 else 0
    writer = None
    frame_seen = 0
    processed = 0
    snapshot_at = {90, 180, 300}
    detection_counts: list[int] = []
    enemy_counts: list[int] = []
    ally_counts: list[int] = []
    track_counts: list[int] = []
    prediction_counts: list[int] = []
    latencies: list[float] = []
    max_missing = 0.0
    visibility: list[bool] = []
    correlations: list[float] = []

    while True:
        ok, frame, _ = source.read()
        if not ok or frame is None:
            break
        frame_seen += 1
        if duration_frames and frame_seen > duration_frames:
            break
        if source._frame_index % step != 0:
            continue
        timestamp = source._frame_index / max(1e-6, source.native_fps)
        result = engine.process(frame, source._frame_index, timestamp)
        logger.log(result)
        detection_counts.append(len(result.detections))
        enemy_counts.append(sum(d.team == "enemy" for d in result.detections))
        ally_counts.append(sum(d.team == "ally" for d in result.detections))
        track_counts.append(len(result.tracks))
        prediction_counts.append(len(result.predictions))
        latencies.append(float(result.metrics.get("latency_ms", 0.0)))
        max_missing = max(max_missing, max((t.missing_s for t in result.tracks), default=0.0))
        visibility.append(bool(result.metrics.get("map_visible", True)))
        correlations.append(float(result.metrics.get("map_correlation", 0.0)))

        if processed in snapshot_at:
            cv2.imwrite(str(args.output / f"snapshot_{timestamp:07.1f}s.png"), compose_snapshot(result.source_frame, result.annotated_minimap, result.tactical_view))
            cv2.imwrite(str(args.output / f"tactical_{timestamp:07.1f}s.png"), result.tactical_view)
            cv2.imwrite(str(args.output / f"minimap_{timestamp:07.1f}s.png"), result.annotated_minimap)

        if args.video_out:
            canvas = compose_snapshot(result.source_frame, result.annotated_minimap, result.tactical_view)
            if writer is None:
                writer = cv2.VideoWriter(
                    str(args.output / "analysis_preview.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    float(args.fps),
                    (canvas.shape[1], canvas.shape[0]),
                )
            writer.write(canvas)
        processed += 1

    if writer is not None:
        writer.release()
    source.release()
    logger.close()

    summary = {
        "video": str(args.video),
        "duration_analyzed_s": round(processed / max(1, args.fps), 2),
        "processed_frames": processed,
        "sampling_fps": args.fps,
        "roi": config.roi,
        "detector": engine.detector.name,
        "static_exclusions_loaded": bool(getattr(engine.detector, "static_exclusions", None)),
        "average_detections": round(statistics.mean(detection_counts), 2) if detection_counts else 0,
        "median_detections": round(statistics.median(detection_counts), 2) if detection_counts else 0,
        "p90_detections": sorted(detection_counts)[int(len(detection_counts) * 0.9)] if detection_counts else 0,
        "average_enemy_detections": round(statistics.mean(enemy_counts), 2) if enemy_counts else 0,
        "average_ally_detections": round(statistics.mean(ally_counts), 2) if ally_counts else 0,
        "average_tracks": round(statistics.mean(track_counts), 2) if track_counts else 0,
        "average_predictions": round(statistics.mean(prediction_counts), 2) if prediction_counts else 0,
        "average_latency_ms": round(statistics.mean(latencies), 2) if latencies else 0,
        "max_missing_s": round(max_missing, 2),
        "map_visible_pct": round(sum(visibility) / len(visibility) * 100, 1) if visibility else 0,
        "occluded_samples": sum(not value for value in visibility),
        "average_map_correlation": round(statistics.mean(correlations), 3) if correlations else 0,
        "session_csv": str(logger.base_dir / "observations.csv") if logger.base_dir else None,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
