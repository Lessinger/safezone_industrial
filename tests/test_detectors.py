"""Tests for pluggable pose detection backends and ROI calibration state."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.calibration_tool import ZoneCalibrator
from src.config import DetectionConfig
from src.detectors import (
    MediaPipePoseDetector,
    MockPoseDetector,
    YoloPoseDetector,
    create_detector,
)
from src.models import ZoneLevel


def test_create_detector_mock_and_invalid() -> None:
    det = create_detector(DetectionConfig(backend="mock"))
    assert isinstance(det, MockPoseDetector)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    persons = det.detect(frame)
    assert len(persons) == 1
    assert "left_ankle" in persons[0].keypoints

    with pytest.raises(ValueError, match="Unknown pose detection backend"):
        create_detector(DetectionConfig(backend="nonexistent"))


def test_yolo_pose_detector_parses_multi_person_results() -> None:
    class StubBoxes:
        def __init__(self) -> None:
            self.xyxyn = np.array([[0.1, 0.2, 0.3, 0.8], [0.5, 0.2, 0.7, 0.85]], dtype=np.float32)
            self.conf = np.array([0.91, 0.84], dtype=np.float32)

        def __len__(self) -> int:
            return len(self.conf)

    class StubKeypoints:
        def __init__(self) -> None:
            # 2 persons x 17 COCO keypoints
            self.xyn = np.full((2, 17, 2), 0.25, dtype=np.float32)
            self.xyn[1, 15] = [0.58, 0.82]  # person 2 left_ankle
            self.conf = np.full((2, 17), 0.88, dtype=np.float32)

    class StubYoloModel:
        def predict(self, frame, **kwargs):
            return [SimpleNamespace(boxes=StubBoxes(), keypoints=StubKeypoints())]

    detector = YoloPoseDetector(
        DetectionConfig(backend="yolo_pose", max_persons=5, min_person_confidence=0.4),
        model=StubYoloModel(),
    )
    detections = detector.detect(np.zeros((240, 320, 3), dtype=np.uint8))
    assert len(detections) == 2
    assert pytest.approx(detections[0].confidence, abs=1e-4) == 0.91
    assert pytest.approx(detections[1].keypoints["left_ankle"].x, abs=1e-4) == 0.58
    assert pytest.approx(detections[1].keypoints["left_ankle"].y, abs=1e-4) == 0.82


def test_mediapipe_pose_detector_parses_multi_person_blazepose_landmarks() -> None:
    def _make_blazepose(ankle_x: float, ankle_y: float):
        lms = [SimpleNamespace(x=0.5, y=0.5, visibility=0.9) for _ in range(33)]
        lms[27] = SimpleNamespace(x=ankle_x, y=ankle_y, visibility=0.95)  # left_ankle
        lms[28] = SimpleNamespace(x=ankle_x + 0.04, y=ankle_y, visibility=0.92)  # right_ankle
        return lms

    class StubLandmarker:
        def detect(self, _rgb):
            return SimpleNamespace(
                pose_landmarks=[_make_blazepose(0.20, 0.75), _make_blazepose(0.60, 0.65)]
            )

    detector = MediaPipePoseDetector(
        DetectionConfig(backend="mediapipe", max_persons=5, min_person_confidence=0.4),
        landmarker=StubLandmarker(),
    )
    detections = detector.detect(np.zeros((240, 320, 3), dtype=np.uint8))
    assert len(detections) == 2
    assert pytest.approx(detections[0].keypoints["left_ankle"].x, abs=1e-4) == 0.20
    assert pytest.approx(detections[1].keypoints["left_ankle"].x, abs=1e-4) == 0.60
    assert detections[0].bbox is not None


def test_zone_calibrator_workflow() -> None:
    cal = ZoneCalibrator([])
    assert len(cal.zones) == 2
    assert cal.active_zone.level == ZoneLevel.WARNING

    with pytest.raises(ValueError, match="3 or more"):
        cal.to_zone_definitions()

    cal.add_pixel_point(100, 100, 1000, 500)
    cal.add_pixel_point(500, 100, 1000, 500)
    cal.add_pixel_point(500, 400, 1000, 500)
    cal.add_pixel_point(999, 499, 1000, 500)
    cal.undo_point()
    assert len(cal.active_zone.points) == 3
    assert cal.active_zone.points[0] == (0.1, 0.2)

    cal.next_zone()
    assert cal.active_zone.level == ZoneLevel.DANGER
    cal.add_new_zone()
    assert len(cal.zones) == 3

    saved = cal.to_zone_definitions()
    assert len(saved) == 1
    assert saved[0].level == ZoneLevel.WARNING
