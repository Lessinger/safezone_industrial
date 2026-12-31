"""Tests for OpticalIntegrityMonitor (blur/occlusion, luminance, frozen frames)."""

import cv2
import numpy as np

from src.config import IntegrityConfig
from src.integrity import OpticalIntegrityMonitor
from src.models import FaultCode


def _make_textured_frame(seed: int = 0) -> np.ndarray:
    """Create a sharp mid-brightness frame with strong edges and varying marker."""
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    tile = 20
    for y in range(0, 240, tile):
        for x in range(0, 320, tile):
            val = 90 if ((x // tile + y // tile) % 2 == 0) else 160
            frame[y : y + tile, x : x + tile] = (val, val, val)
    # Shift a high-contrast block per frame to simulate natural scene motion.
    shift = (seed * 19) % 240
    cv2.rectangle(frame, (shift, 20), (shift + 40, 80), (220, 220, 220), -1)
    return frame


def test_healthy_sharp_frame() -> None:
    monitor = OpticalIntegrityMonitor(IntegrityConfig(min_laplacian_variance=45.0))
    status = monitor.evaluate(_make_textured_frame(1))
    assert status.healthy is True
    assert status.fault_code == FaultCode.NONE
    assert status.laplacian_variance >= 45.0


def test_disconnected_camera_none_frame() -> None:
    monitor = OpticalIntegrityMonitor(IntegrityConfig())
    status = monitor.evaluate(None)
    assert status.healthy is False
    assert status.fault_code == FaultCode.CAMERA_DISCONNECTED


def test_blurred_or_occluded_lens() -> None:
    monitor = OpticalIntegrityMonitor(IntegrityConfig(min_laplacian_variance=45.0))
    flat_gray = np.full((240, 320, 3), 120, dtype=np.uint8)
    status = monitor.evaluate(flat_gray)
    assert status.healthy is False
    assert FaultCode.BLUR_OR_OCCLUDED in status.fault_code
    assert FaultCode.TOO_DARK not in status.fault_code


def test_pitch_black_occlusion_even_with_noise() -> None:
    monitor = OpticalIntegrityMonitor(IntegrityConfig(min_brightness=20.0))
    rng = np.random.default_rng(42)
    noisy_dark = rng.integers(0, 12, size=(240, 320, 3), dtype=np.uint8)
    status = monitor.evaluate(noisy_dark)
    assert status.healthy is False
    assert FaultCode.TOO_DARK in status.fault_code


def test_overexposed_glare() -> None:
    monitor = OpticalIntegrityMonitor(IntegrityConfig(max_brightness=240.0))
    glare = np.full((240, 320, 3), 252, dtype=np.uint8)
    status = monitor.evaluate(glare)
    assert status.healthy is False
    assert FaultCode.TOO_BRIGHT in status.fault_code


def test_frozen_stream_detection_and_recovery() -> None:
    monitor = OpticalIntegrityMonitor(
        IntegrityConfig(
            min_laplacian_variance=45.0,
            frozen_frame_diff_threshold=0.5,
            max_frozen_frames=3,
        )
    )
    frozen_frame = _make_textured_frame(0)

    # First frame initializes history; next 2 identical frames stay below threshold.
    assert monitor.evaluate(frozen_frame).healthy is True
    assert monitor.evaluate(frozen_frame).healthy is True
    assert monitor.evaluate(frozen_frame).healthy is True

    # 3rd consecutive identical comparison triggers FROZEN_FRAME.
    faulted = monitor.evaluate(frozen_frame)
    assert faulted.healthy is False
    assert FaultCode.FROZEN_FRAME in faulted.fault_code
    assert faulted.frozen_frame_count == 3

    # A new distinct frame immediately clears the frozen fault.
    recovered = monitor.evaluate(_make_textured_frame(5))
    assert recovered.healthy is True
    assert recovered.fault_code == FaultCode.NONE
    assert recovered.frozen_frame_count == 0
