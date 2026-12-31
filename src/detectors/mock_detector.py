"""Deterministic mock pose detector for testing, CI, and weight-free demonstrations."""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence

import numpy as np

from src.detectors.base import PoseDetector
from src.models import BoundingBox, Keypoint, PersonDetection


class MockPoseDetector(PoseDetector):
    """Generates synthetic human poses without requiring ML weights or GPU.

    Can either replay a fixed list/callback of detections (for tests) or animate
    a simulated operator walking horizontally across the scene (for demos).
    """

    def __init__(
        self,
        provider: Optional[Callable[[int], Sequence[PersonDetection]]] = None,
        animate_intrusion: bool = True,
    ) -> None:
        self._provider = provider
        self._animate_intrusion = animate_intrusion
        self._step = 0

    @property
    def name(self) -> str:
        return "mock_pose_detector"

    def detect(self, frame: np.ndarray) -> List[PersonDetection]:
        step = self._step
        self._step += 1

        if self._provider is not None:
            return list(self._provider(step))

        if not self._animate_intrusion:
            return []

        # Smoothly oscillate an operator across x in [0.08, 0.92] at y=0.65.
        cx = 0.50 + 0.42 * math.sin(step * 0.05)
        foot_y = 0.65
        knee_y = 0.55
        hip_y = 0.46
        shoulder_y = 0.34
        wrist_y = 0.44

        keypoints = {
            "left_shoulder": Keypoint("left_shoulder", cx - 0.03, shoulder_y, 0.95),
            "right_shoulder": Keypoint("right_shoulder", cx + 0.03, shoulder_y, 0.95),
            "left_elbow": Keypoint("left_elbow", cx - 0.05, 0.39, 0.92),
            "right_elbow": Keypoint("right_elbow", cx + 0.05, 0.39, 0.92),
            "left_wrist": Keypoint("left_wrist", cx - 0.06, wrist_y, 0.90),
            "right_wrist": Keypoint("right_wrist", cx + 0.06, wrist_y, 0.90),
            "left_hip": Keypoint("left_hip", cx - 0.02, hip_y, 0.95),
            "right_hip": Keypoint("right_hip", cx + 0.02, hip_y, 0.95),
            "left_knee": Keypoint("left_knee", cx - 0.02, knee_y, 0.95),
            "right_knee": Keypoint("right_knee", cx + 0.02, knee_y, 0.95),
            "left_ankle": Keypoint("left_ankle", cx - 0.02, foot_y, 0.95),
            "right_ankle": Keypoint("right_ankle", cx + 0.02, foot_y, 0.95),
        }
        bbox = BoundingBox(
            x1=max(0.0, cx - 0.06),
            y1=0.28,
            x2=min(1.0, cx + 0.06),
            y2=foot_y,
        )
        return [PersonDetection(confidence=0.95, keypoints=keypoints, bbox=bbox, track_id=1)]
