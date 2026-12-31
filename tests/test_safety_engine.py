"""Unit tests for SafetyEngine (multi-person, tracking modes, multi-zone, inertia, fail-safe)."""

from src.config import SafetyConfig
from src.models import (
    BoundingBox,
    FaultCode,
    IntegrityStatus,
    Keypoint,
    PersonDetection,
    TrackingMode,
    ZoneDefinition,
    ZoneLevel,
)
from src.safety_engine import SafetyEngine


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _healthy() -> IntegrityStatus:
    return IntegrityStatus(
        healthy=True,
        fault_code=FaultCode.NONE,
        laplacian_variance=150.0,
        mean_brightness=120.0,
    )


def _zones() -> list[ZoneDefinition]:
    return [
        ZoneDefinition(
            name="warning_zone",
            level=ZoneLevel.WARNING,
            points=((0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)),
        ),
        ZoneDefinition(
            name="danger_zone",
            level=ZoneLevel.DANGER,
            points=((0.4, 0.4), (0.6, 0.4), (0.6, 0.6), (0.4, 0.6)),
        ),
    ]


def test_multi_person_detects_second_intruder() -> None:
    clock = FakeClock()
    engine = SafetyEngine(_zones(), SafetyConfig(off_delay_seconds=2.0), clock=clock)

    safe_person = PersonDetection(
        confidence=0.95,
        keypoints={"left_ankle": Keypoint("left_ankle", 0.05, 0.05, 0.9)},
    )
    intruder = PersonDetection(
        confidence=0.92,
        keypoints={"right_ankle": Keypoint("right_ankle", 0.50, 0.50, 0.9)},
    )

    snap = engine.evaluate([safe_person, intruder], _healthy())
    assert snap.persons_detected == 2
    assert snap.danger_intrusion is True
    assert snap.warning_intrusion is True
    assert snap.system_ok is False
    assert "danger_zone" in snap.triggered_zones


def test_warning_zone_keeps_system_ok_but_sets_warning() -> None:
    engine = SafetyEngine(_zones(), SafetyConfig(off_delay_seconds=2.0), clock=FakeClock())
    person_in_warning = PersonDetection(
        confidence=0.9,
        keypoints={"left_ankle": Keypoint("left_ankle", 0.25, 0.50, 0.9)},
    )

    snap = engine.evaluate([person_in_warning], _healthy())
    assert snap.warning_intrusion is True
    assert snap.danger_intrusion is False
    assert snap.system_ok is True


def test_ankles_with_fallback_catches_occluded_legs() -> None:
    engine = SafetyEngine(
        _zones(),
        SafetyConfig(off_delay_seconds=2.0),
        tracking_mode=TrackingMode.ANKLES_WITH_FALLBACK,
        min_keypoint_confidence=0.35,
        clock=FakeClock(),
    )
    # Ankles occluded (low confidence), but knees are visible inside danger zone.
    occluded_person = PersonDetection(
        confidence=0.88,
        keypoints={
            "left_ankle": Keypoint("left_ankle", 0.1, 0.1, 0.10),
            "right_ankle": Keypoint("right_ankle", 0.1, 0.1, 0.05),
            "left_knee": Keypoint("left_knee", 0.50, 0.50, 0.85),
        },
    )
    snap = engine.evaluate([occluded_person], _healthy())
    assert snap.danger_intrusion is True
    assert snap.system_ok is False

    # Even if all keypoints are occluded, falls back to bbox bottom-center.
    bbox_only_person = PersonDetection(
        confidence=0.80,
        keypoints={},
        bbox=BoundingBox(0.45, 0.30, 0.55, 0.50),
    )
    engine2 = SafetyEngine(
        _zones(),
        SafetyConfig(off_delay_seconds=2.0),
        tracking_mode=TrackingMode.ANKLES_WITH_FALLBACK,
        clock=FakeClock(),
    )
    snap2 = engine2.evaluate([bbox_only_person], _healthy())
    assert snap2.danger_intrusion is True


def test_full_body_mode_catches_arm_reach_while_ankles_only_ignores_it() -> None:
    reaching_operator = PersonDetection(
        confidence=0.93,
        keypoints={
            "left_ankle": Keypoint("left_ankle", 0.30, 0.70, 0.95),   # Outside danger
            "right_ankle": Keypoint("right_ankle", 0.32, 0.70, 0.95), # Outside danger
            "right_wrist": Keypoint("right_wrist", 0.48, 0.50, 0.90), # Reaching INSIDE danger!
        },
    )

    full_body_engine = SafetyEngine(
        _zones(),
        SafetyConfig(off_delay_seconds=2.0),
        tracking_mode=TrackingMode.FULL_BODY,
        clock=FakeClock(),
    )
    ankles_only_engine = SafetyEngine(
        _zones(),
        SafetyConfig(off_delay_seconds=2.0),
        tracking_mode=TrackingMode.ANKLES_ONLY,
        clock=FakeClock(),
    )

    assert full_body_engine.evaluate([reaching_operator], _healthy()).danger_intrusion is True
    assert ankles_only_engine.evaluate([reaching_operator], _healthy()).danger_intrusion is False


def test_off_delay_inertia_and_heartbeat_toggle() -> None:
    clock = FakeClock(start=10.0)
    engine = SafetyEngine(_zones(), SafetyConfig(off_delay_seconds=2.0), clock=clock)
    intruder = PersonDetection(
        confidence=0.95,
        keypoints={"left_ankle": Keypoint("left_ankle", 0.50, 0.50, 0.95)},
    )

    # t=10.0: Intrusion detected
    s1 = engine.evaluate([intruder], _healthy())
    assert s1.danger_intrusion is True
    assert s1.system_ok is False
    assert s1.heartbeat is True

    # t=11.0 (1.0s later): Target occluded/gone, inertia MUST hold alarm!
    clock.advance(1.0)
    s2 = engine.evaluate([], _healthy())
    assert s2.raw_danger_detected is False
    assert s2.danger_intrusion is True
    assert s2.system_ok is False
    assert s2.inertia_remaining_sec == 1.0
    assert s2.heartbeat is False

    # t=12.1 (2.1s after last detection): Inertia expires -> safe to resume
    clock.advance(1.1)
    s3 = engine.evaluate([], _healthy())
    assert s3.danger_intrusion is False
    assert s3.system_ok is True
    assert s3.inertia_remaining_sec == 0.0
    assert s3.heartbeat is True


def test_camera_fault_forces_failsafe_system_ok_false() -> None:
    engine = SafetyEngine(_zones(), SafetyConfig(off_delay_seconds=2.0), clock=FakeClock())
    faulty = IntegrityStatus(
        healthy=False,
        fault_code=FaultCode.BLUR_OR_OCCLUDED | FaultCode.TOO_DARK,
        laplacian_variance=3.2,
        mean_brightness=5.0,
    )
    snap = engine.evaluate([], faulty)
    assert snap.camera_fault is True
    assert snap.system_ok is False
    assert snap.active_fault_code == int(FaultCode.BLUR_OR_OCCLUDED | FaultCode.TOO_DARK)


def test_l_shaped_non_convex_polygon() -> None:
    l_zone = ZoneDefinition(
        name="l_cell",
        level=ZoneLevel.DANGER,
        points=((0.1, 0.1), (0.6, 0.1), (0.6, 0.3), (0.3, 0.3), (0.3, 0.8), (0.1, 0.8)),
    )
    engine = SafetyEngine([l_zone], SafetyConfig(off_delay_seconds=0.0), clock=FakeClock())

    inside_vertical_leg = PersonDetection(
        confidence=0.9,
        keypoints={"left_ankle": Keypoint("left_ankle", 0.20, 0.60, 0.9)},
    )
    inside_cutout = PersonDetection(
        confidence=0.9,
        keypoints={"left_ankle": Keypoint("left_ankle", 0.50, 0.60, 0.9)},
    )

    assert engine.evaluate([inside_vertical_leg], _healthy()).danger_intrusion is True
    assert engine.evaluate([inside_cutout], _healthy()).danger_intrusion is False
