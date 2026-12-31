"""Typed YAML configuration loading, validation, and zone persistence."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

import yaml

from src.models import TrackingMode, ZoneDefinition, ZoneLevel

VALID_BACKENDS = ("yolo_pose", "mediapipe", "mock")
VALID_SECURITY_POLICIES = (
    "None",
    "Basic256Sha256_Sign",
    "Basic256Sha256_SignAndEncrypt",
)


@dataclass(frozen=True)
class CameraConfig:
    source: Union[int, str] = 0
    width: int = 1280
    height: int = 720
    loop_video: bool = True
    framerate_sync: bool = True
    display_window: bool = True


@dataclass(frozen=True)
class YoloConfig:
    model_path: str = "yolo11n-pose.pt"
    device: str = "auto"
    imgsz: int = 640


@dataclass(frozen=True)
class MediaPipeConfig:
    model_path: str = "models/pose_landmarker_lite.task"


@dataclass(frozen=True)
class DetectionConfig:
    backend: str = "yolo_pose"
    tracking_mode: TrackingMode = TrackingMode.ANKLES_WITH_FALLBACK
    max_persons: int = 5
    min_person_confidence: float = 0.40
    min_keypoint_confidence: float = 0.35
    yolo: YoloConfig = field(default_factory=YoloConfig)
    mediapipe: MediaPipeConfig = field(default_factory=MediaPipeConfig)


@dataclass(frozen=True)
class SafetyConfig:
    off_delay_seconds: float = 2.0
    watchdog_timeout_seconds: float = 1.5
    reset_inertia_on_video_loop: bool = False


@dataclass(frozen=True)
class IntegrityConfig:
    min_laplacian_variance: float = 45.0
    min_brightness: float = 20.0
    max_brightness: float = 240.0
    frozen_frame_diff_threshold: float = 0.5
    max_frozen_frames: int = 15


@dataclass(frozen=True)
class OpcUaNodesConfig:
    system_ok: str = "ns=2;s=SafeZone.SystemOk"
    danger_intrusion: str = "ns=2;s=SafeZone.DangerIntrusion"
    warning_intrusion: str = "ns=2;s=SafeZone.WarningIntrusion"
    camera_fault: str = "ns=2;s=SafeZone.CameraFault"
    heartbeat: str = "ns=2;s=SafeZone.Heartbeat"
    persons_detected: str = "ns=2;s=SafeZone.PersonsDetected"
    active_fault_code: str = "ns=2;s=SafeZone.ActiveFaultCode"
    last_cycle_ms: str = "ns=2;s=SafeZone.LastCycleMs"


@dataclass(frozen=True)
class OpcUaConfig:
    use_mock_server: bool = True
    endpoint: str = "opc.tcp://127.0.0.1:4840/safezone/server/"
    namespace_uri: str = "urn:safezone:industrial:plc"
    timeout_seconds: float = 2.0
    reconnect_interval_seconds: float = 2.0
    security_policy: str = "None"
    certificate_path: str = ""
    private_key_path: str = ""
    username: str = ""
    password: str = ""
    nodes: OpcUaNodesConfig = field(default_factory=OpcUaNodesConfig)


@dataclass(frozen=True)
class AppConfig:
    camera: CameraConfig
    detection: DetectionConfig
    safety: SafetyConfig
    integrity: IntegrityConfig
    opcua: OpcUaConfig
    zones: Tuple[ZoneDefinition, ...]


def _parse_zones(raw_zones: Any) -> Tuple[ZoneDefinition, ...]:
    if not isinstance(raw_zones, list) or not raw_zones:
        raise ValueError("Configuration must define at least one safety zone under 'zones'.")

    parsed: List[ZoneDefinition] = []
    seen_names: set[str] = set()

    for idx, item in enumerate(raw_zones):
        if not isinstance(item, dict):
            raise ValueError(f"Zone at index {idx} must be a mapping.")

        name = str(item.get("name", f"zone_{idx}")).strip()
        if not name:
            raise ValueError(f"Zone at index {idx} has an empty name.")
        if name in seen_names:
            raise ValueError(f"Duplicate zone name '{name}' in configuration.")
        seen_names.add(name)

        try:
            level = ZoneLevel(str(item.get("level", "danger")).lower())
        except ValueError as exc:
            raise ValueError(
                f"Zone '{name}' has invalid level '{item.get('level')}'. "
                f"Expected one of {[lvl.value for lvl in ZoneLevel]}."
            ) from exc

        raw_points = item.get("points")
        if not isinstance(raw_points, list) or len(raw_points) < 3:
            raise ValueError(
                f"Zone '{name}' must define at least 3 polygon vertices (got {raw_points!r})."
            )

        points: List[Tuple[float, float]] = []
        for pt_idx, pt in enumerate(raw_points):
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                raise ValueError(f"Zone '{name}' vertex {pt_idx} must be a [x, y] pair.")
            x, y = float(pt[0]), float(pt[1])
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(
                    f"Zone '{name}' vertex {pt_idx} ({x}, {y}) must be normalized within [0.0, 1.0]."
                )
            points.append((x, y))

        parsed.append(ZoneDefinition(name=name, level=level, points=tuple(points)))

    return tuple(parsed)


def load_config(config_path: Union[str, Path] = "config/settings.yaml") -> AppConfig:
    """Load and validate application configuration from a YAML file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw: Dict[str, Any] = yaml.safe_load(fh) or {}

    cam_raw = raw.get("camera", {})
    camera = CameraConfig(
        source=cam_raw.get("source", 0),
        width=int(cam_raw.get("width", 1280)),
        height=int(cam_raw.get("height", 720)),
        loop_video=bool(cam_raw.get("loop_video", True)),
        framerate_sync=bool(cam_raw.get("framerate_sync", True)),
        display_window=bool(cam_raw.get("display_window", True)),
    )

    det_raw = raw.get("detection", {})
    backend = str(det_raw.get("backend", "yolo_pose")).lower()
    if backend not in VALID_BACKENDS:
        raise ValueError(
            f"Unsupported detection backend '{backend}'. Expected one of {VALID_BACKENDS}."
        )
    try:
        tracking_mode = TrackingMode(
            str(det_raw.get("tracking_mode", TrackingMode.ANKLES_WITH_FALLBACK.value)).lower()
        )
    except ValueError as exc:
        raise ValueError(
            f"Unsupported tracking_mode '{det_raw.get('tracking_mode')}'. "
            f"Expected one of {[m.value for m in TrackingMode]}."
        ) from exc

    yolo_raw = det_raw.get("yolo", {})
    mp_raw = det_raw.get("mediapipe", {})
    detection = DetectionConfig(
        backend=backend,
        tracking_mode=tracking_mode,
        max_persons=int(det_raw.get("max_persons", 5)),
        min_person_confidence=float(det_raw.get("min_person_confidence", 0.40)),
        min_keypoint_confidence=float(det_raw.get("min_keypoint_confidence", 0.35)),
        yolo=YoloConfig(
            model_path=str(yolo_raw.get("model_path", "yolo11n-pose.pt")),
            device=str(yolo_raw.get("device", "auto")),
            imgsz=int(yolo_raw.get("imgsz", 640)),
        ),
        mediapipe=MediaPipeConfig(
            model_path=str(mp_raw.get("model_path", "models/pose_landmarker_lite.task")),
        ),
    )
    if detection.max_persons < 1:
        raise ValueError("detection.max_persons must be >= 1.")

    saf_raw = raw.get("safety", {})
    safety = SafetyConfig(
        off_delay_seconds=float(saf_raw.get("off_delay_seconds", 2.0)),
        watchdog_timeout_seconds=float(saf_raw.get("watchdog_timeout_seconds", 1.5)),
        reset_inertia_on_video_loop=bool(saf_raw.get("reset_inertia_on_video_loop", False)),
    )
    if safety.off_delay_seconds < 0 or safety.watchdog_timeout_seconds <= 0:
        raise ValueError("Invalid safety timing values in configuration.")

    int_raw = raw.get("integrity", {})
    integrity = IntegrityConfig(
        min_laplacian_variance=float(int_raw.get("min_laplacian_variance", 45.0)),
        min_brightness=float(int_raw.get("min_brightness", 20.0)),
        max_brightness=float(int_raw.get("max_brightness", 240.0)),
        frozen_frame_diff_threshold=float(int_raw.get("frozen_frame_diff_threshold", 0.5)),
        max_frozen_frames=int(int_raw.get("max_frozen_frames", 15)),
    )
    if integrity.min_brightness >= integrity.max_brightness:
        raise ValueError("integrity.min_brightness must be lower than integrity.max_brightness.")
    if integrity.max_frozen_frames < 1:
        raise ValueError("integrity.max_frozen_frames must be >= 1.")

    opc_raw = raw.get("opcua", {})
    security_policy = str(opc_raw.get("security_policy", "None"))
    if security_policy not in VALID_SECURITY_POLICIES:
        raise ValueError(
            f"Unsupported opcua.security_policy '{security_policy}'. "
            f"Expected one of {VALID_SECURITY_POLICIES}."
        )
    if security_policy != "None" and (
        not opc_raw.get("certificate_path") or not opc_raw.get("private_key_path")
    ):
        raise ValueError(
            "opcua.certificate_path and opcua.private_key_path are required when security_policy != 'None'."
        )

    nodes_raw = opc_raw.get("nodes", {})
    nodes = OpcUaNodesConfig(
        system_ok=str(nodes_raw.get("system_ok", OpcUaNodesConfig.system_ok)),
        danger_intrusion=str(
            nodes_raw.get("danger_intrusion", OpcUaNodesConfig.danger_intrusion)
        ),
        warning_intrusion=str(
            nodes_raw.get("warning_intrusion", OpcUaNodesConfig.warning_intrusion)
        ),
        camera_fault=str(nodes_raw.get("camera_fault", OpcUaNodesConfig.camera_fault)),
        heartbeat=str(nodes_raw.get("heartbeat", OpcUaNodesConfig.heartbeat)),
        persons_detected=str(
            nodes_raw.get("persons_detected", OpcUaNodesConfig.persons_detected)
        ),
        active_fault_code=str(
            nodes_raw.get("active_fault_code", OpcUaNodesConfig.active_fault_code)
        ),
        last_cycle_ms=str(nodes_raw.get("last_cycle_ms", OpcUaNodesConfig.last_cycle_ms)),
    )

    opcua = OpcUaConfig(
        use_mock_server=bool(opc_raw.get("use_mock_server", True)),
        endpoint=str(opc_raw.get("endpoint", OpcUaConfig.endpoint)),
        namespace_uri=str(opc_raw.get("namespace_uri", OpcUaConfig.namespace_uri)),
        timeout_seconds=float(opc_raw.get("timeout_seconds", 2.0)),
        reconnect_interval_seconds=float(opc_raw.get("reconnect_interval_seconds", 2.0)),
        security_policy=security_policy,
        certificate_path=str(opc_raw.get("certificate_path", "")),
        private_key_path=str(opc_raw.get("private_key_path", "")),
        username=str(opc_raw.get("username", "")),
        password=str(opc_raw.get("password", "")),
        nodes=nodes,
    )

    zones = _parse_zones(raw.get("zones"))

    return AppConfig(
        camera=camera,
        detection=detection,
        safety=safety,
        integrity=integrity,
        opcua=opcua,
        zones=zones,
    )


def save_zones(config_path: Union[str, Path], zones: Sequence[ZoneDefinition]) -> None:
    """Persist updated normalized zone definitions back into settings.yaml."""
    if not zones:
        raise ValueError("Cannot save an empty list of zones.")

    path = Path(config_path)
    raw: Dict[str, Any] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}

    raw["zones"] = [
        {
            "name": zone.name,
            "level": zone.level.value,
            "points": [[round(float(x), 4), round(float(y), 4)] for x, y in zone.points],
        }
        for zone in zones
    ]

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(raw, fh, sort_keys=False, default_flow_style=False)
