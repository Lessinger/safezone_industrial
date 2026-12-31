"""SafeZone Industrial v0.2 — Main Real-Time Vision & OPC UA Safety Engine.

Supports:
  - Live cameras, RTSP streams, looping MP4 demonstration videos (with FPS sync),
    and an in-memory synthetic feed (`--synthetic-video`) for headless testing.
  - Pluggable multi-person pose detectors (YOLO-Pose, MediaPipe PoseLandmarker, Mock).
  - Multi-zone ROI evaluation (Warning + Danger), optical integrity checks, and
    2.0s off-delay logical safety inertia.
  - Deterministic OPC UA publication with optional embedded mock PLC server.

Usage:
    python -m src.main_vision_system --config config/settings.yaml
    python src/main_vision_system.py --backend mock --synthetic-video --headless --max-frames 30
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Allow execution both as `python -m src.main_vision_system` and `python src/main_vision_system.py`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import AppConfig, load_config
from src.detectors import PoseDetector, create_detector
from src.integrity import OpticalIntegrityMonitor
from src.models import (
    FaultCode,
    IntegrityStatus,
    PersonDetection,
    SafetySnapshot,
    TrackingMode,
    ZoneDefinition,
    ZoneLevel,
)
from src.opcua import OpcUaSyncBridge
from src.safety_engine import SafetyEngine

logger = logging.getLogger(__name__)

# Skeleton limb connections using standardized COCO-17 names for HUD visualization.
SKELETON_EDGES: Tuple[Tuple[str, str], ...] = (
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
)


class SyntheticFrameSource:
    """In-memory textured frame generator for hardware-free demos and smoke tests."""

    def __init__(self, width: int = 1280, height: int = 720, fps: float = 30.0) -> None:
        self._width = width
        self._height = height
        self._fps = fps
        self._frame_idx = 0
        # Pre-generate high-texture factory-floor checkerboard base so Laplacian variance stays healthy.
        grid = np.zeros((height, width, 3), dtype=np.uint8)
        tile = 40
        for y in range(0, height, tile):
            for x in range(0, width, tile):
                color = (95, 100, 105) if ((x // tile + y // tile) % 2 == 0) else (130, 135, 140)
                grid[y : y + tile, x : x + tile] = color
        self._base = grid

    @property
    def fps(self) -> float:
        return self._fps

    def read(self) -> Tuple[bool, np.ndarray]:
        frame = self._base.copy()
        # Draw a subtle moving conveyor marker so inter-frame diff stays non-zero (not frozen).
        marker_x = (self._frame_idx * 17) % max(1, self._width - 60)
        cv2.rectangle(frame, (marker_x, 20), (marker_x + 50, 50), (190, 190, 190), -1)
        self._frame_idx += 1
        return True, frame

    def release(self) -> None:
        pass


def render_overlay(
    frame: np.ndarray,
    zones: Sequence[ZoneDefinition],
    detections: Sequence[PersonDetection],
    snapshot: SafetySnapshot,
    integrity: IntegrityStatus,
    detector_name: str,
    opcua_connected: bool,
    mock_plc_state: Optional[Dict[str, Any]] = None,
    min_kp_conf: float = 0.35,
) -> np.ndarray:
    """Draw zones, poses, violating keypoints, and industrial status HUD on a copy of frame."""
    canvas = frame.copy()
    height, width = canvas.shape[:2]

    # 1. Semi-transparent polygonal zones
    overlay = canvas.copy()
    for zone in zones:
        pts = np.array(zone.to_pixel_polygon(width, height), dtype=np.int32)
        triggered = zone.name in snapshot.triggered_zones
        if zone.level == ZoneLevel.DANGER:
            color = (0, 0, 235) if (triggered or snapshot.danger_intrusion) else (0, 80, 200)
        else:
            color = (0, 190, 255) if triggered else (0, 150, 200)

        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=3 if triggered else 2)
        label_pos = (int(pts[0][0]) + 6, max(24, int(pts[0][1]) + 22))
        cv2.putText(
            canvas,
            f"{zone.name} [{zone.level.value.upper()}]",
            label_pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, canvas)

    # 2. Detected persons, skeletons, and keypoints
    for person in detections:
        if person.bbox is not None:
            p1 = (int(person.bbox.x1 * width), int(person.bbox.y1 * height))
            p2 = (int(person.bbox.x2 * width), int(person.bbox.y2 * height))
            cv2.rectangle(canvas, p1, p2, (200, 220, 60), 2)

        for a_name, b_name in SKELETON_EDGES:
            kp_a = person.keypoints.get(a_name)
            kp_b = person.keypoints.get(b_name)
            if (
                kp_a
                and kp_b
                and kp_a.confidence >= min_kp_conf
                and kp_b.confidence >= min_kp_conf
            ):
                pa = (int(kp_a.x * width), int(kp_a.y * height))
                pb = (int(kp_b.x * width), int(kp_b.y * height))
                cv2.line(canvas, pa, pb, (80, 255, 120), 2, cv2.LINE_AA)

        for kp in person.keypoints.values():
            if kp.confidence >= min_kp_conf:
                px, py = int(kp.x * width), int(kp.y * height)
                cv2.circle(canvas, (px, py), 4, (255, 255, 0), -1)

    # Highlight violating keypoints prominently
    for vx, vy in snapshot.violating_points:
        cv2.circle(canvas, (int(vx * width), int(vy * height)), 9, (0, 0, 255), -1)
        cv2.circle(canvas, (int(vx * width), int(vy * height)), 12, (255, 255, 255), 2)

    # 3. Top status banner
    if snapshot.camera_fault:
        banner_color = (0, 0, 180)
        status_text = f"CAMERA FAULT ({FaultCode(snapshot.active_fault_code).name})"
    elif snapshot.danger_intrusion:
        banner_color = (0, 0, 220)
        status_text = (
            f"DANGER INTRUSION | E-STOP ACTIVE (Inertia: {snapshot.inertia_remaining_sec:.1f}s)"
        )
    elif snapshot.warning_intrusion:
        banner_color = (0, 145, 235)
        status_text = "WARNING ZONE | REDUCED SPEED"
    else:
        banner_color = (30, 145, 45)
        status_text = "SYSTEM OK | ZONE CLEAR"

    cv2.rectangle(canvas, (0, 0), (width, 66), banner_color, -1)
    cv2.putText(
        canvas,
        status_text,
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    plc_str = ""
    if mock_plc_state:
        plc_str = f" | MockPLC E-Stop={mock_plc_state.get('plc_emergency_stop')}"
    telemetry = (
        f"Detector: {detector_name} | Persons: {snapshot.persons_detected} | "
        f"OPC UA: {'ONLINE' if opcua_connected else 'OFFLINE'} | "
        f"HB: {int(snapshot.heartbeat)} | LapVar: {integrity.laplacian_variance:.0f} | "
        f"Cycle: {snapshot.last_cycle_ms:.1f}ms{plc_str}"
    )
    cv2.putText(
        canvas,
        telemetry,
        (16, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return canvas


def run_vision_system(
    config: AppConfig,
    max_frames: Optional[int] = None,
    use_synthetic_video: bool = False,
) -> List[SafetySnapshot]:
    """Run the main real-time safety monitoring loop and return processed snapshots."""
    stop_requested = False

    def _handle_signal(signum, _frame) -> None:
        nonlocal stop_requested
        logger.info("Signal %s received. Initiating fail-safe shutdown...", signum)
        stop_requested = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle_signal)
        except ValueError:
            # Signal handlers can only be registered from the main thread.
            pass

    detector: PoseDetector = create_detector(config.detection)
    integrity_monitor = OpticalIntegrityMonitor(config.integrity)
    safety_engine = SafetyEngine(
        zones=config.zones,
        safety_config=config.safety,
        tracking_mode=config.detection.tracking_mode,
        min_keypoint_confidence=config.detection.min_keypoint_confidence,
    )
    opcua_bridge = OpcUaSyncBridge(
        config=config.opcua,
        watchdog_timeout_seconds=config.safety.watchdog_timeout_seconds,
    )

    is_video_file = isinstance(config.camera.source, str) and not config.camera.source.startswith(
        ("rtsp://", "http://", "https://")
    )
    cap: Optional[Any] = None
    target_frame_period: float = 0.0
    snapshots: List[SafetySnapshot] = []

    try:
        opcua_bridge.start()

        if use_synthetic_video:
            cap = SyntheticFrameSource(width=config.camera.width, height=config.camera.height)
            target_frame_period = (1.0 / cap.fps) if config.camera.framerate_sync else 0.0
            logger.info("Started SafeZone Industrial with synthetic video source.")
        else:
            cap = cv2.VideoCapture(config.camera.source)
            if isinstance(config.camera.source, int):
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.camera.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.camera.height)
            if not cap.isOpened():
                logger.error("Unable to open video source: %r", config.camera.source)
            elif is_video_file and config.camera.framerate_sync:
                fps = cap.get(cv2.CAP_PROP_FPS)
                if fps and fps > 1.0:
                    target_frame_period = 1.0 / fps

        frame_count = 0
        logger.info(
            "SafeZone loop running | detector=%s | tracking=%s | opcua=%s (mock=%s)",
            detector.name,
            config.detection.tracking_mode.value,
            config.opcua.endpoint,
            config.opcua.use_mock_server,
        )

        while not stop_requested:
            if max_frames is not None and frame_count >= max_frames:
                break

            cycle_start = time.perf_counter()
            ret, frame = cap.read() if cap is not None else (False, None)

            if not ret and is_video_file and config.camera.loop_video and cap is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                integrity_monitor.reset()
                if config.safety.reset_inertia_on_video_loop:
                    safety_engine.reset_inertia()
                ret, frame = cap.read()

            integrity = integrity_monitor.evaluate(frame if ret else None)

            detections: List[PersonDetection] = []
            if integrity.healthy and frame is not None:
                detections = detector.detect(frame)

            cycle_ms = (time.perf_counter() - cycle_start) * 1000.0
            snapshot = safety_engine.evaluate(
                detections=detections,
                integrity=integrity,
                cycle_ms=cycle_ms,
            )
            opcua_bridge.publish(snapshot)
            snapshots.append(snapshot)
            frame_count += 1

            if config.camera.display_window and frame is not None:
                mock_state = opcua_bridge.get_mock_plc_state() if config.opcua.use_mock_server else None
                vis = render_overlay(
                    frame=frame,
                    zones=config.zones,
                    detections=detections,
                    snapshot=snapshot,
                    integrity=integrity,
                    detector_name=detector.name,
                    opcua_connected=opcua_bridge.connected,
                    mock_plc_state=mock_state,
                    min_kp_conf=config.detection.min_keypoint_confidence,
                )
                cv2.imshow("SafeZone Industrial v0.2 (OPC UA)", vis)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q")):
                    logger.info("Operator pressed 'Q'. Stopping safely...")
                    break

            if target_frame_period > 0.0:
                elapsed = time.perf_counter() - cycle_start
                sleep_time = target_frame_period - elapsed
                if sleep_time > 0.0:
                    time.sleep(sleep_time)
    finally:
        if cap is not None:
            cap.release()
        if config.camera.display_window:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        detector.close()
        opcua_bridge.stop()
        logger.info("SafeZone Industrial terminated safely after %d frames.", len(snapshots))

    return snapshots


def _parse_source(raw: str) -> Any:
    return int(raw) if raw.isdigit() else raw


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logging.getLogger("asyncua").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description="SafeZone Industrial v0.2 Vision & OPC UA Engine")
    parser.add_argument("--config", default="config/settings.yaml", help="Path to YAML config file.")
    parser.add_argument("--source", default=None, help="Override camera index or video/RTSP path.")
    parser.add_argument(
        "--backend",
        choices=["yolo_pose", "mediapipe", "mock"],
        default=None,
        help="Override pose detector backend.",
    )
    parser.add_argument(
        "--tracking-mode",
        choices=[m.value for m in TrackingMode],
        default=None,
        help="Override keypoint tracking strategy.",
    )
    parser.add_argument("--headless", action="store_true", help="Disable OpenCV display window.")
    parser.add_argument(
        "--synthetic-video",
        action="store_true",
        help="Use in-memory textured frames instead of opening a camera/file.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop automatically after processing N frames.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.source is not None:
        cfg = replace(cfg, camera=replace(cfg.camera, source=_parse_source(args.source)))
    if args.headless:
        cfg = replace(cfg, camera=replace(cfg.camera, display_window=False))
    if args.backend is not None:
        cfg = replace(cfg, detection=replace(cfg.detection, backend=args.backend))
    if args.tracking_mode is not None:
        cfg = replace(
            cfg,
            detection=replace(cfg.detection, tracking_mode=TrackingMode(args.tracking_mode)),
        )

    run_vision_system(
        config=cfg,
        max_frames=args.max_frames,
        use_synthetic_video=args.synthetic_video,
    )


if __name__ == "__main__":
    main()
