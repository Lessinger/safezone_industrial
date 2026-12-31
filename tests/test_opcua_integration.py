"""End-to-end OPC UA integration tests (real asyncua Client <-> Mock PLC Server)."""

from __future__ import annotations

import asyncio
import socket
from dataclasses import replace

import pytest

from src.config import OpcUaConfig, load_config
from src.main_vision_system import run_vision_system
from src.models import SafetySnapshot
from src.opcua import OpcUaMockPlcServer, OpcUaSafetyClient


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.mark.asyncio
async def test_opcua_client_server_publish_intrusion_and_watchdog() -> None:
    port = _find_free_port()
    opc_cfg = OpcUaConfig(
        use_mock_server=True,
        endpoint=f"opc.tcp://127.0.0.1:{port}/safezone/server/",
        timeout_seconds=2.0,
    )

    async with OpcUaMockPlcServer(config=opc_cfg, watchdog_timeout_seconds=0.35) as server:
        # Initial fail-safe PLC state before any vision handshake
        initial = await server.read_state()
        assert initial["plc_emergency_stop"] is True
        assert initial["plc_watchdog_fault"] is True

        client = OpcUaSafetyClient(opc_cfg)
        assert await client.connect() is True

        # Publish two healthy cycles with alternating heartbeat -> PLC E-Stop clears!
        snap1 = SafetySnapshot(
            system_ok=True,
            danger_intrusion=False,
            warning_intrusion=False,
            camera_fault=False,
            heartbeat=True,
            persons_detected=0,
            active_fault_code=0,
            last_cycle_ms=12.5,
        )
        assert await client.publish(snap1) is True
        await asyncio.sleep(0.10)

        snap2 = replace(snap1, heartbeat=False, persons_detected=1, warning_intrusion=True)
        assert await client.publish(snap2) is True
        await asyncio.sleep(0.12)

        healthy_state = await server.read_state()
        assert healthy_state["system_ok"] is True
        assert healthy_state["warning_intrusion"] is True
        assert healthy_state["danger_intrusion"] is False
        assert healthy_state["persons_detected"] == 1
        assert healthy_state["plc_watchdog_fault"] is False
        assert healthy_state["plc_emergency_stop"] is False

        # Publish a danger intrusion -> PLC immediately asserts E-Stop!
        snap3 = replace(snap2, heartbeat=True, system_ok=False, danger_intrusion=True)
        assert await client.publish(snap3) is True
        await asyncio.sleep(0.12)

        danger_state = await server.read_state()
        assert danger_state["danger_intrusion"] is True
        assert danger_state["system_ok"] is False
        assert danger_state["plc_emergency_stop"] is True

        # Recover to healthy, then freeze heartbeat past watchdog_timeout (0.35s)
        snap4 = replace(snap1, heartbeat=False)
        assert await client.publish(snap4) is True
        await asyncio.sleep(0.10)
        assert (await server.read_state())["plc_emergency_stop"] is False

        await asyncio.sleep(0.45)
        wd_state = await server.read_state()
        assert wd_state["plc_watchdog_fault"] is True
        assert wd_state["plc_emergency_stop"] is True

        # Graceful disconnect forces SystemOk=False
        await client.disconnect()
        final_state = await server.read_state()
        assert final_state["system_ok"] is False
        assert final_state["plc_emergency_stop"] is True


def test_end_to_end_vision_loop_with_embedded_opcua_mock() -> None:
    port = _find_free_port()
    base_cfg = load_config("config/settings.yaml")
    test_cfg = replace(
        base_cfg,
        camera=replace(base_cfg.camera, display_window=False, framerate_sync=False),
        detection=replace(base_cfg.detection, backend="mock"),
        opcua=replace(
            base_cfg.opcua,
            use_mock_server=True,
            endpoint=f"opc.tcp://127.0.0.1:{port}/safezone/server/",
        ),
    )

    snapshots = run_vision_system(test_cfg, max_frames=12, use_synthetic_video=True)
    assert len(snapshots) == 12
    # Mock operator starts at x=0.50, y=0.65 (inside danger zone) -> triggers danger intrusion.
    assert any(s.danger_intrusion for s in snapshots)
    assert all(not s.camera_fault for s in snapshots)
    # Heartbeat must alternate strictly every cycle.
    heartbeats = [s.heartbeat for s in snapshots]
    assert all(heartbeats[i] != heartbeats[i - 1] for i in range(1, len(heartbeats)))
