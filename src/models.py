"""Core domain models for SafeZone Industrial."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntFlag
from typing import Dict, List, Optional, Tuple


class ZoneLevel(str, Enum):
    """Severity level of a monitored polygonal zone."""

    WARNING = "warning"
    DANGER = "danger"


class TrackingMode(str, Enum):
    """Keypoint evaluation strategy against configured ROI polygons."""

    ANKLES_ONLY = "ankles_only"
    ANKLES_WITH_FALLBACK = "ankles_with_fallback"
    FULL_BODY = "full_body"


class FaultCode(IntFlag):
    """Bitmask published to OPC UA for granular sensory/system diagnostics."""

    NONE = 0
    BLUR_OR_OCCLUDED = 1 << 0       # 1: Laplacian variance below threshold
    TOO_DARK = 1 << 1               # 2: Mean luminance below threshold
    TOO_BRIGHT = 1 << 2             # 4: Mean luminance above threshold
    FROZEN_FRAME = 1 << 3           # 8: Consecutive identical frames detected
    CAMERA_DISCONNECTED = 1 << 4    # 16: Video capture failed to read a frame


# Standard COCO-17 keypoint names used across all pose detector backends.
KEYPOINT_NAMES: Tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

ANKLE_KEYPOINTS: Tuple[str, ...] = ("left_ankle", "right_ankle")
FALLBACK_KEYPOINT_TIERS: Tuple[Tuple[str, ...], ...] = (
    ("left_ankle", "right_ankle"),
    ("left_knee", "right_knee"),
    ("left_hip", "right_hip"),
)
FULL_BODY_KEYPOINTS: Tuple[str, ...] = (
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)


@dataclass(frozen=True)
class Keypoint:
    """Single detected body landmark in normalized frame coordinates [0.0, 1.0]."""

    name: str
    x: float
    y: float
    confidence: float


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned person bounding box in normalized frame coordinates [0.0, 1.0]."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def bottom_center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, self.y2)


@dataclass(frozen=True)
class PersonDetection:
    """Normalized pose estimation output for a single detected person."""

    confidence: float
    keypoints: Dict[str, Keypoint] = field(default_factory=dict)
    bbox: Optional[BoundingBox] = None
    track_id: Optional[int] = None


@dataclass(frozen=True)
class ZoneDefinition:
    """Polygonal Region of Interest defined in normalized coordinates [0.0, 1.0]."""

    name: str
    level: ZoneLevel
    points: Tuple[Tuple[float, float], ...]

    def to_pixel_polygon(self, width: int, height: int) -> List[Tuple[int, int]]:
        """Scale normalized coordinates to integer pixel coordinates."""
        return [(int(round(px * width)), int(round(py * height))) for px, py in self.points]


@dataclass(frozen=True)
class IntegrityStatus:
    """Result of optical/sensory integrity checks on the current video frame."""

    healthy: bool
    fault_code: FaultCode
    laplacian_variance: float
    mean_brightness: float
    frame_diff: Optional[float] = None
    frozen_frame_count: int = 0


@dataclass(frozen=True)
class SafetySnapshot:
    """Complete deterministic safety state published to OPC UA on every cycle."""

    system_ok: bool
    danger_intrusion: bool
    warning_intrusion: bool
    camera_fault: bool
    heartbeat: bool
    persons_detected: int
    active_fault_code: int
    last_cycle_ms: float
    inertia_remaining_sec: float = 0.0
    raw_danger_detected: bool = False
    triggered_zones: Tuple[str, ...] = ()
    violating_points: Tuple[Tuple[float, float], ...] = ()
