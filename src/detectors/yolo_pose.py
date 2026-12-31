"""Ultralytics YOLO-Pose multi-person detection backend."""

from __future__ import annotations

from typing import Any, List, Optional

import numpy as np

from src.config import DetectionConfig
from src.detectors.base import PoseDetector
from src.models import BoundingBox, KEYPOINT_NAMES, Keypoint, PersonDetection


class YoloPoseDetector(PoseDetector):
    """Multi-person pose detector backed by Ultralytics YOLO-Pose (e.g. yolo11n-pose.pt).

    Supports simultaneous detection of multiple operators in industrial scenes and
    outputs standardized COCO-17 keypoints in normalized [0.0, 1.0] coordinates.
    """

    def __init__(self, config: DetectionConfig, model: Optional[Any] = None) -> None:
        self._config = config
        if model is not None:
            self._model = model
        else:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError(
                    "The 'ultralytics' package is required for detection.backend='yolo_pose'. "
                    "Install it with: pip install ultralytics"
                ) from exc
            self._model = YOLO(config.yolo.model_path)

    @property
    def name(self) -> str:
        return f"yolo_pose ({self._config.yolo.model_path})"

    def detect(self, frame: np.ndarray) -> List[PersonDetection]:
        if frame is None or frame.size == 0:
            return []

        height, width = frame.shape[:2]
        if height <= 0 or width <= 0:
            return []

        predict_kwargs: dict[str, Any] = {
            "conf": self._config.min_person_confidence,
            "imgsz": self._config.yolo.imgsz,
            "max_det": self._config.max_persons,
            "verbose": False,
        }
        if self._config.yolo.device and self._config.yolo.device != "auto":
            predict_kwargs["device"] = self._config.yolo.device

        results = self._model.predict(frame, **predict_kwargs)
        if not results:
            return []

        return self._parse_result(results[0], width=width, height=height)

    def _parse_result(self, result: Any, width: int, height: int) -> List[PersonDetection]:
        boxes = getattr(result, "boxes", None)
        keypoints_obj = getattr(result, "keypoints", None)
        if boxes is None or len(boxes) == 0:
            return []

        xyxyn = boxes.xyxyn.cpu().numpy() if hasattr(boxes.xyxyn, "cpu") else np.asarray(boxes.xyxyn)
        confs = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)

        kpts_xyn = None
        kpts_conf = None
        if keypoints_obj is not None and getattr(keypoints_obj, "xyn", None) is not None:
            kpts_xyn = (
                keypoints_obj.xyn.cpu().numpy()
                if hasattr(keypoints_obj.xyn, "cpu")
                else np.asarray(keypoints_obj.xyn)
            )
            if getattr(keypoints_obj, "conf", None) is not None:
                kpts_conf = (
                    keypoints_obj.conf.cpu().numpy()
                    if hasattr(keypoints_obj.conf, "cpu")
                    else np.asarray(keypoints_obj.conf)
                )

        detections: List[PersonDetection] = []
        count = min(len(confs), self._config.max_persons)

        for idx in range(count):
            person_conf = float(confs[idx])
            if person_conf < self._config.min_person_confidence:
                continue

            x1, y1, x2, y2 = (float(v) for v in xyxyn[idx])
            bbox = BoundingBox(
                x1=max(0.0, min(1.0, x1)),
                y1=max(0.0, min(1.0, y1)),
                x2=max(0.0, min(1.0, x2)),
                y2=max(0.0, min(1.0, y2)),
            )

            kp_map: dict[str, Keypoint] = {}
            if kpts_xyn is not None and idx < len(kpts_xyn):
                person_kpts = kpts_xyn[idx]
                person_kp_confs = kpts_conf[idx] if kpts_conf is not None and idx < len(kpts_conf) else None
                for kp_idx, kp_name in enumerate(KEYPOINT_NAMES):
                    if kp_idx >= len(person_kpts):
                        break
                    kx, ky = float(person_kpts[kp_idx][0]), float(person_kpts[kp_idx][1])
                    kc = float(person_kp_confs[kp_idx]) if person_kp_confs is not None else person_conf
                    # Ignore uninitialized (0, 0) keypoints returned by YOLO when absent.
                    if kx == 0.0 and ky == 0.0 and kc == 0.0:
                        continue
                    kp_map[kp_name] = Keypoint(
                        name=kp_name,
                        x=max(0.0, min(1.0, kx)),
                        y=max(0.0, min(1.0, ky)),
                        confidence=kc,
                    )

            detections.append(
                PersonDetection(
                    confidence=person_conf,
                    keypoints=kp_map,
                    bbox=bbox,
                )
            )

        return detections
