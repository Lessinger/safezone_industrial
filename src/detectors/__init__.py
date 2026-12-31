"""Detector factory and public exports."""

from __future__ import annotations

from src.config import DetectionConfig
from src.detectors.base import PoseDetector
from src.detectors.mediapipe_pose import MediaPipePoseDetector
from src.detectors.mock_detector import MockPoseDetector
from src.detectors.yolo_pose import YoloPoseDetector


def create_detector(config: DetectionConfig) -> PoseDetector:
    """Instantiate the pose detection backend configured in settings.yaml."""
    backend = config.backend.lower()
    if backend == "yolo_pose":
        return YoloPoseDetector(config)
    if backend == "mediapipe":
        return MediaPipePoseDetector(config)
    if backend == "mock":
        return MockPoseDetector()
    raise ValueError(f"Unknown pose detection backend: '{config.backend}'")


__all__ = [
    "PoseDetector",
    "YoloPoseDetector",
    "MediaPipePoseDetector",
    "MockPoseDetector",
    "create_detector",
]
