"""Deterministic multi-zone safety evaluation engine with off-delay inertia."""

from __future__ import annotations

import time
from typing import Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.config import SafetyConfig
from src.models import (
    ANKLE_KEYPOINTS,
    FALLBACK_KEYPOINT_TIERS,
    FULL_BODY_KEYPOINTS,
    IntegrityStatus,
    PersonDetection,
    SafetySnapshot,
    TrackingMode,
    ZoneDefinition,
    ZoneLevel,
)


def point_in_polygon(point: Tuple[float, float], polygon: Sequence[Tuple[float, float]]) -> bool:
    """Return True if a normalized (x, y) point lies inside or on the boundary of polygon.

    Boundary points return True intentionally (fail-safe bias).
    """
    contour = np.array(polygon, dtype=np.float32).reshape((-1, 1, 2))
    pt = (float(point[0]), float(point[1]))
    return cv2.pointPolygonTest(contour, pt, measureDist=False) >= 0


def extract_monitored_points(
    person: PersonDetection,
    mode: TrackingMode,
    min_keypoint_confidence: float,
) -> List[Tuple[float, float]]:
    """Select which body coordinates of a detected person are tested against ROI polygons.

    - ANKLES_ONLY: left/right ankles above confidence threshold.
    - ANKLES_WITH_FALLBACK: ankles -> knees -> hips -> bounding-box bottom-center,
      preventing blind spots when lower legs are occluded by machinery/pallets.
    - FULL_BODY: all visible upper & lower body landmarks (wrists, elbows, shoulders,
      hips, knees, ankles), catching arm/torso reach into danger zones.
    """
    points: List[Tuple[float, float]] = []

    if mode == TrackingMode.ANKLES_ONLY:
        for name in ANKLE_KEYPOINTS:
            kp = person.keypoints.get(name)
            if kp and kp.confidence >= min_keypoint_confidence:
                points.append((kp.x, kp.y))
        return points

    if mode == TrackingMode.ANKLES_WITH_FALLBACK:
        for tier in FALLBACK_KEYPOINT_TIERS:
            tier_points = [
                (kp.x, kp.y)
                for name in tier
                if (kp := person.keypoints.get(name)) is not None
                and kp.confidence >= min_keypoint_confidence
            ]
            if tier_points:
                return tier_points
        if person.bbox is not None:
            return [person.bbox.bottom_center]
        return []

    if mode == TrackingMode.FULL_BODY:
        for name in FULL_BODY_KEYPOINTS:
            kp = person.keypoints.get(name)
            if kp and kp.confidence >= min_keypoint_confidence:
                points.append((kp.x, kp.y))
        if not points and person.bbox is not None:
            points.append(person.bbox.bottom_center)
        return points

    raise ValueError(f"Unsupported tracking mode: {mode}")


class SafetyEngine:
    """Evaluates multi-person detections and optical integrity into deterministic PLC states.

    Fail-safe guarantees:
      - Positive safety (`system_ok = True` ONLY when camera is healthy and danger is clear).
      - Off-delay safety inertia (`off_delay_seconds`) persists `danger_intrusion = True`
        after a person disappears or gets temporarily occluded inside a danger zone.
      - Heartbeat boolean alternates on every evaluation cycle for PLC watchdog supervision.
    """

    def __init__(
        self,
        zones: Sequence[ZoneDefinition],
        safety_config: SafetyConfig,
        tracking_mode: TrackingMode = TrackingMode.ANKLES_WITH_FALLBACK,
        min_keypoint_confidence: float = 0.35,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._zones = tuple(zones)
        self._config = safety_config
        self._tracking_mode = tracking_mode
        self._min_kp_conf = min_keypoint_confidence
        self._clock = clock

        self._last_danger_ts: Optional[float] = None
        self._heartbeat: bool = False

    def reset_inertia(self) -> None:
        """Clear the off-delay inertia timer (e.g., optional on demo video rewind)."""
        self._last_danger_ts = None

    def evaluate(
        self,
        detections: Sequence[PersonDetection],
        integrity: IntegrityStatus,
        cycle_ms: float = 0.0,
    ) -> SafetySnapshot:
        """Compute the next deterministic SafetySnapshot for OPC UA publication."""
        now = self._clock()
        self._heartbeat = not self._heartbeat

        raw_danger = False
        warning_active = False
        triggered_zones: List[str] = []
        violating_points: List[Tuple[float, float]] = []

        if integrity.healthy:
            for person in detections:
                monitored_pts = extract_monitored_points(
                    person=person,
                    mode=self._tracking_mode,
                    min_keypoint_confidence=self._min_kp_conf,
                )
                for zone in self._zones:
                    zone_hit = False
                    for pt in monitored_pts:
                        if point_in_polygon(pt, zone.points):
                            zone_hit = True
                            violating_points.append(pt)
                    if zone_hit:
                        if zone.name not in triggered_zones:
                            triggered_zones.append(zone.name)
                        if zone.level == ZoneLevel.DANGER:
                            raw_danger = True
                        elif zone.level == ZoneLevel.WARNING:
                            warning_active = True

        # Logical safety inertia (Off-Delay timer) for danger intrusions.
        if raw_danger:
            self._last_danger_ts = now
            danger_latched = True
            inertia_remaining = self._config.off_delay_seconds
        elif self._last_danger_ts is not None:
            elapsed = max(0.0, now - self._last_danger_ts)
            remaining = self._config.off_delay_seconds - elapsed
            if remaining > 0.0:
                danger_latched = True
                inertia_remaining = remaining
            else:
                self._last_danger_ts = None
                danger_latched = False
                inertia_remaining = 0.0
        else:
            danger_latched = False
            inertia_remaining = 0.0

        camera_fault = not integrity.healthy
        # Positive safety: system_ok is True strictly when sensor is healthy and no danger state exists.
        system_ok = (not camera_fault) and (not danger_latched)

        return SafetySnapshot(
            system_ok=system_ok,
            danger_intrusion=danger_latched,
            warning_intrusion=warning_active,
            camera_fault=camera_fault,
            heartbeat=self._heartbeat,
            persons_detected=len(detections) if integrity.healthy else 0,
            active_fault_code=int(integrity.fault_code),
            last_cycle_ms=float(cycle_ms),
            inertia_remaining_sec=round(inertia_remaining, 3),
            raw_danger_detected=raw_danger,
            triggered_zones=tuple(triggered_zones),
            violating_points=tuple(violating_points),
        )
