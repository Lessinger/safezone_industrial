"""Abstract interface for pluggable multi-person pose estimation backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

import numpy as np

from src.models import PersonDetection


class PoseDetector(ABC):
    """Contract implemented by all pose detection backends (YOLO-Pose, MediaPipe, Mock)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier of the detector backend."""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> List[PersonDetection]:
        """Run multi-person pose estimation on a BGR OpenCV frame.

        Returns detections with coordinates normalized to [0.0, 1.0].
        """

    def close(self) -> None:
        """Release model/accelerator resources."""

    def __enter__(self) -> "PoseDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
