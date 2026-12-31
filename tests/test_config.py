"""Tests for YAML configuration loading, validation, and zone persistence."""

from pathlib import Path

import pytest
import yaml

from src.config import load_config, save_zones
from src.models import TrackingMode, ZoneDefinition, ZoneLevel


def test_load_default_settings_yaml() -> None:
    cfg = load_config("config/settings.yaml")
    assert cfg.detection.backend == "yolo_pose"
    assert cfg.detection.tracking_mode == TrackingMode.ANKLES_WITH_FALLBACK
    assert cfg.detection.max_persons >= 2
    assert cfg.opcua.use_mock_server is True
    assert cfg.opcua.endpoint.startswith("opc.tcp://")
    assert len(cfg.zones) == 2
    assert {z.level for z in cfg.zones} == {ZoneLevel.WARNING, ZoneLevel.DANGER}


def test_invalid_polygon_less_than_three_points(tmp_path: Path) -> None:
    cfg_file = tmp_path / "bad.yaml"
    cfg_file.write_text(
        yaml.safe_dump(
            {
                "zones": [
                    {"name": "bad_zone", "level": "danger", "points": [[0.1, 0.1], [0.5, 0.5]]}
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="at least 3"):
        load_config(cfg_file)


def test_invalid_out_of_range_zone_coordinates(tmp_path: Path) -> None:
    cfg_file = tmp_path / "bad_coords.yaml"
    cfg_file.write_text(
        yaml.safe_dump(
            {
                "zones": [
                    {
                        "name": "bad_coords",
                        "level": "danger",
                        "points": [[0.0, 0.0], [1.2, 0.0], [0.5, 0.5]],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="normalized"):
        load_config(cfg_file)


def test_security_policy_requires_certificates(tmp_path: Path) -> None:
    cfg_file = tmp_path / "bad_sec.yaml"
    cfg_file.write_text(
        yaml.safe_dump(
            {
                "opcua": {"security_policy": "Basic256Sha256_SignAndEncrypt"},
                "zones": [
                    {
                        "name": "z1",
                        "level": "danger",
                        "points": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9]],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="certificate_path"):
        load_config(cfg_file)


def test_save_zones_preserves_other_settings(tmp_path: Path) -> None:
    cfg_file = tmp_path / "settings.yaml"
    cfg_file.write_text(
        yaml.safe_dump(
            {
                "detection": {"backend": "mediapipe", "tracking_mode": "full_body"},
                "zones": [
                    {
                        "name": "old",
                        "level": "danger",
                        "points": [[0.1, 0.1], [0.2, 0.1], [0.2, 0.2]],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    new_zones = [
        ZoneDefinition(
            name="l_shaped_danger",
            level=ZoneLevel.DANGER,
            points=((0.1, 0.1), (0.6, 0.1), (0.6, 0.4), (0.4, 0.4), (0.4, 0.8), (0.1, 0.8)),
        )
    ]
    save_zones(cfg_file, new_zones)

    reloaded = load_config(cfg_file)
    assert reloaded.detection.backend == "mediapipe"
    assert reloaded.detection.tracking_mode == TrackingMode.FULL_BODY
    assert len(reloaded.zones) == 1
    assert reloaded.zones[0].name == "l_shaped_danger"
    assert len(reloaded.zones[0].points) == 6
