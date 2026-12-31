"""Interactive Multi-Zone Polygonal ROI Calibration Tool for SafeZone Industrial.

Supports arbitrary N >= 3 vertex polygons for both WARNING and DANGER zones and
persists resolution-independent normalized [0.0, 1.0] coordinates to settings.yaml.

Controls:
  Left Click   : Add vertex to active zone
  Right Click  : Undo last vertex in active zone
  Tab          : Switch active zone
  N            : Add a new zone (toggling warning/danger)
  U            : Undo last vertex
  C            : Clear active zone vertices
  S            : Save all valid zones (>= 3 vertices) to config/settings.yaml
  Q / Esc      : Exit without saving

Usage:
    python -m src.calibration_tool --config config/settings.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, save_zones
from src.models import ZoneDefinition, ZoneLevel

logger = logging.getLogger(__name__)


@dataclass
class EditableZone:
    name: str
    level: ZoneLevel
    points: List[Tuple[float, float]] = field(default_factory=list)


class ZoneCalibrator:
    """Interactive state holder for multi-zone polygonal ROI calibration."""

    def __init__(self, initial_zones: List[ZoneDefinition]) -> None:
        self.zones: List[EditableZone] = [
            EditableZone(name=z.name, level=z.level, points=list(z.points))
            for z in initial_zones
        ]
        if not self.zones:
            self.zones = [
                EditableZone(name="robot_cell_warning", level=ZoneLevel.WARNING),
                EditableZone(name="robot_cell_danger", level=ZoneLevel.DANGER),
            ]
        self.active_idx: int = 0

    @property
    def active_zone(self) -> EditableZone:
        return self.zones[self.active_idx]

    def add_pixel_point(self, x: int, y: int, width: int, height: int) -> None:
        if width <= 0 or height <= 0:
            return
        nx = max(0.0, min(1.0, x / float(width)))
        ny = max(0.0, min(1.0, y / float(height)))
        self.active_zone.points.append((nx, ny))

    def undo_point(self) -> None:
        if self.active_zone.points:
            self.active_zone.points.pop()

    def clear_active(self) -> None:
        self.active_zone.points.clear()

    def next_zone(self) -> None:
        self.active_idx = (self.active_idx + 1) % len(self.zones)

    def add_new_zone(self) -> None:
        next_level = (
            ZoneLevel.DANGER
            if self.active_zone.level == ZoneLevel.WARNING
            else ZoneLevel.WARNING
        )
        new_name = f"zone_{len(self.zones) + 1}_{next_level.value}"
        self.zones.append(EditableZone(name=new_name, level=next_level))
        self.active_idx = len(self.zones) - 1

    def to_zone_definitions(self) -> List[ZoneDefinition]:
        valid = [
            ZoneDefinition(name=z.name, level=z.level, points=tuple(z.points))
            for z in self.zones
            if len(z.points) >= 3
        ]
        if not valid:
            raise ValueError("At least one zone must contain 3 or more vertices before saving.")
        return valid


def draw_calibration_frame(frame: np.ndarray, calibrator: ZoneCalibrator) -> np.ndarray:
    """Render all editable zones and interactive instructions onto a frame."""
    canvas = frame.copy()
    height, width = canvas.shape[:2]

    for idx, zone in enumerate(calibrator.zones):
        is_active = idx == calibrator.active_idx
        color = (0, 0, 240) if zone.level == ZoneLevel.DANGER else (0, 190, 255)
        thickness = 3 if is_active else 2

        pix_pts = [(int(round(px * width)), int(round(py * height))) for px, py in zone.points]
        for pt_i, pt in enumerate(pix_pts):
            cv2.circle(canvas, pt, 6 if is_active else 4, color, -1)
            cv2.putText(
                canvas,
                str(pt_i + 1),
                (pt[0] + 7, pt[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        if len(pix_pts) >= 2:
            arr = np.array(pix_pts, dtype=np.int32)
            cv2.polylines(canvas, [arr], isClosed=(len(pix_pts) >= 3), color=color, thickness=thickness)

    active = calibrator.active_zone
    header = (
        f"ACTIVE ZONE [{calibrator.active_idx + 1}/{len(calibrator.zones)}]: "
        f"{active.name} ({active.level.value.upper()}) | Vertices: {len(active.points)}"
    )
    controls = "LClick: Add | RClick/U: Undo | Tab: Switch Zone | N: New Zone | C: Clear | S: Save | Q: Quit"

    cv2.rectangle(canvas, (0, 0), (width, 62), (25, 25, 25), -1)
    cv2.putText(canvas, header, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, controls, (14, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 220, 255), 1, cv2.LINE_AA)
    return canvas


def run_calibration(config_path: str, source_override: str | None = None) -> None:
    cfg = load_config(config_path)
    source = (
        (int(source_override) if source_override.isdigit() else source_override)
        if source_override is not None
        else cfg.camera.source
    )

    cap = cv2.VideoCapture(source)
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.camera.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.camera.height)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source for calibration: {source!r}")

    calibrator = ZoneCalibrator(list(cfg.zones))
    window_name = "SafeZone Industrial - Multi-Zone ROI Calibration"
    frame_dims = [cfg.camera.width, cfg.camera.height]

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            calibrator.add_pixel_point(x, y, frame_dims[0], frame_dims[1])
        elif event == cv2.EVENT_RBUTTONDOWN:
            calibrator.undo_point()

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, _on_mouse)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                if isinstance(source, str):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                logger.error("Failed to capture frame from camera during calibration.")
                break

            frame_dims[1], frame_dims[0] = frame.shape[:2]
            rendered = draw_calibration_frame(frame, calibrator)
            cv2.imshow(window_name, rendered)

            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                logger.info("Calibration exited without saving.")
                break
            elif key == 9:  # Tab
                calibrator.next_zone()
            elif key in (ord("u"), ord("U")):
                calibrator.undo_point()
            elif key in (ord("c"), ord("C")):
                calibrator.clear_active()
            elif key in (ord("n"), ord("N")):
                calibrator.add_new_zone()
            elif key in (ord("s"), ord("S")):
                try:
                    valid_zones = calibrator.to_zone_definitions()
                    save_zones(config_path, valid_zones)
                    logger.info("Saved %d calibrated zone(s) to %s", len(valid_zones), config_path)
                    break
                except ValueError as exc:
                    logger.warning("Cannot save calibration yet: %s", exc)
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="SafeZone Industrial ROI Calibration Tool")
    parser.add_argument("--config", default="config/settings.yaml", help="Path to YAML config file.")
    parser.add_argument("--source", default=None, help="Override camera index or video path.")
    args = parser.parse_args()
    run_calibration(args.config, args.source)


if __name__ == "__main__":
    main()
