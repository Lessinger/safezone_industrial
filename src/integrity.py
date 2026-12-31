"""Sensory and optical integrity monitoring for industrial camera streams."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from src.config import IntegrityConfig
from src.models import FaultCode, IntegrityStatus


class OpticalIntegrityMonitor:
    """Detects lens occlusion, focus loss, lighting anomalies, and frozen streams.

    Combines three complementary checks to eliminate blind spots of using
    Laplacian variance alone:
      1. Laplacian variance -> detects blur, dirt, hand/tape covering lens.
      2. Mean grayscale luminance -> detects pitch-black occlusion (even with
         high-ISO sensor noise) and direct blinding light / washout.
      3. Inter-frame difference -> detects frozen USB/RTSP camera feeds that
         keep repeating the last sharp frame.
    """

    def __init__(self, config: IntegrityConfig) -> None:
        self._config = config
        self._prev_gray_small: Optional[np.ndarray] = None
        self._frozen_count: int = 0

    def reset(self) -> None:
        """Reset temporal frame comparison state (e.g., on camera reconnect)."""
        self._prev_gray_small = None
        self._frozen_count = 0

    def evaluate(self, frame: Optional[np.ndarray]) -> IntegrityStatus:
        """Evaluate the sensory health of a BGR (or grayscale) video frame."""
        if frame is None or frame.size == 0:
            self._frozen_count = 0
            return IntegrityStatus(
                healthy=False,
                fault_code=FaultCode.CAMERA_DISCONNECTED,
                laplacian_variance=0.0,
                mean_brightness=0.0,
                frame_diff=None,
                frozen_frame_count=0,
            )

        if frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame

        laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mean_brightness = float(np.mean(gray))

        fault = FaultCode.NONE
        if laplacian_var < self._config.min_laplacian_variance:
            fault |= FaultCode.BLUR_OR_OCCLUDED
        if mean_brightness < self._config.min_brightness:
            fault |= FaultCode.TOO_DARK
        if mean_brightness > self._config.max_brightness:
            fault |= FaultCode.TOO_BRIGHT

        # Downsample for fast, noise-tolerant inter-frame freeze comparison.
        gray_small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
        frame_diff: Optional[float] = None
        if self._prev_gray_small is not None:
            diff = cv2.absdiff(gray_small, self._prev_gray_small)
            frame_diff = float(np.mean(diff))
            if frame_diff < self._config.frozen_frame_diff_threshold:
                self._frozen_count += 1
            else:
                self._frozen_count = 0
        else:
            self._frozen_count = 0

        self._prev_gray_small = gray_small

        if self._frozen_count >= self._config.max_frozen_frames:
            fault |= FaultCode.FROZEN_FRAME

        return IntegrityStatus(
            healthy=(fault == FaultCode.NONE),
            fault_code=fault,
            laplacian_variance=laplacian_var,
            mean_brightness=mean_brightness,
            frame_diff=frame_diff,
            frozen_frame_count=self._frozen_count,
        )
