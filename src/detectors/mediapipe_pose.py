"""Google MediaPipe PoseLandmarker (Tasks API) multi-person detection backend."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from src.config import DetectionConfig
from src.detectors.base import PoseDetector
from src.models import BoundingBox, Keypoint, PersonDetection

# Mapping from BlazePose 33-landmark indices to standardized COCO-17 names.
BLAZEPOSE_TO_COCO: Dict[str, int] = {
    "nose": 0,
    "left_eye": 2,
    "right_eye": 5,
    "left_ear": 7,
    "right_ear": 8,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}


class MediaPipePoseDetector(PoseDetector):
    """Multi-person pose detector built on the modern MediaPipe Tasks PoseLandmarker API.

    Unlike the legacy `mp.solutions.pose` (which was limited to a single person per frame),
    `PoseLandmarker` supports `num_poses > 1` so multiple operators can be tracked safely.
    """

    def __init__(
        self,
        config: DetectionConfig,
        landmarker: Optional[Any] = None,
        mp_module: Optional[Any] = None,
    ) -> None:
        self._config = config
        self._mp = mp_module

        if landmarker is not None:
            self._landmarker = landmarker
            return

        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
        except ImportError as exc:
            raise RuntimeError(
                "The 'mediapipe' package (>=0.10.14) is required for detection.backend='mediapipe'. "
                "Install it with: pip install mediapipe"
            ) from exc

        model_path = Path(config.mediapipe.model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe PoseLandmarker model not found at '{model_path}'. "
                "Download 'pose_landmarker_lite.task' or 'pose_landmarker_full.task' from "
                "https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker#models "
                "and place it at the configured path."
            )

        self._mp = mp
        options = mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_poses=config.max_persons,
            min_pose_detection_confidence=config.min_person_confidence,
            min_pose_presence_confidence=config.min_person_confidence,
            min_tracking_confidence=config.min_keypoint_confidence,
        )
        self._landmarker = mp_vision.PoseLandmarker.create_from_options(options)

    @property
    def name(self) -> str:
        return f"mediapipe_pose_landmarker ({self._config.mediapipe.model_path})"

    def detect(self, frame: np.ndarray) -> List[PersonDetection]:
        if frame is None or frame.size == 0:
            return []

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if self._mp is not None:
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            result = self._landmarker.detect(mp_image)
        else:
            # Allows unit tests to inject a stub landmarker without importing mediapipe.
            result = self._landmarker.detect(rgb)

        return self._parse_result(result)

    def _parse_result(self, result: Any) -> List[PersonDetection]:
        pose_landmarks_list = getattr(result, "pose_landmarks", None) or []
        detections: List[PersonDetection] = []

        for landmarks in pose_landmarks_list[: self._config.max_persons]:
            kp_map: Dict[str, Keypoint] = {}
            xs: List[float] = []
            ys: List[float] = []
            visibilities: List[float] = []

            for coco_name, bp_idx in BLAZEPOSE_TO_COCO.items():
                if bp_idx >= len(landmarks):
                    continue
                lm = landmarks[bp_idx]
                conf = float(getattr(lm, "visibility", getattr(lm, "presence", 1.0)))
                x = max(0.0, min(1.0, float(lm.x)))
                y = max(0.0, min(1.0, float(lm.y)))
                kp_map[coco_name] = Keypoint(name=coco_name, x=x, y=y, confidence=conf)
                visibilities.append(conf)
                if conf >= self._config.min_keypoint_confidence:
                    xs.append(x)
                    ys.append(y)

            avg_conf = float(sum(visibilities) / len(visibilities)) if visibilities else 0.0
            if avg_conf < self._config.min_person_confidence:
                continue

            bbox = (
                BoundingBox(x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys))
                if xs and ys
                else None
            )
            detections.append(PersonDetection(confidence=avg_conf, keypoints=kp_map, bbox=bbox))

        return detections

    def close(self) -> None:
        if hasattr(self._landmarker, "close"):
            self._landmarker.close()
