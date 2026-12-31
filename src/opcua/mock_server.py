"""Built-in OPC UA Mock PLC Server with PLC-side Watchdog supervision.

Allows full end-to-end testing, FMEA simulation, and demonstrations without
a physical Siemens S7-1200/S7-1500 PLC. Can be launched embedded via
`opcua.use_mock_server: true` or standalone:

    python -m src.opcua.mock_server --config config/settings.yaml
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import time
from typing import Any, Dict, Optional

from asyncua import Server, ua

from src.config import OpcUaConfig, load_config

logger = logging.getLogger(__name__)


class OpcUaMockPlcServer:
    """Simulated industrial PLC exposing SafeZone OPC UA tags and watchdog logic."""

    def __init__(
        self,
        config: OpcUaConfig,
        watchdog_timeout_seconds: float = 1.5,
    ) -> None:
        self._config = config
        self._watchdog_timeout = watchdog_timeout_seconds
        self._server: Optional[Server] = None
        self._nodes: Dict[str, Any] = {}
        self._watchdog_task: Optional[asyncio.Task[None]] = None
        self._running = False

    async def start(self) -> None:
        """Initialize address space, start the OPC UA server, and launch watchdog loop."""
        server = Server()
        await server.init()
        server.set_endpoint(self._config.endpoint)
        server.set_server_name("SafeZone Industrial Mock PLC (OPC UA)")

        # Security policy None for local mock; clients connect without certificates.
        server.set_security_policy([ua.SecurityPolicyType.NoSecurity])

        ns_idx = await server.register_namespace(self._config.namespace_uri)
        objects = server.nodes.objects
        safety_obj = await objects.add_object(ns_idx, "SafeZone_Safety")

        nodes_cfg = self._config.nodes

        async def _create_var(
            node_id_str: str,
            browse_name: str,
            init_val: Any,
            vtype: ua.VariantType,
        ) -> Any:
            nid = ua.NodeId.from_string(node_id_str)
            qname = ua.QualifiedName(browse_name, ns_idx)
            variant = ua.Variant(init_val, vtype)
            if hasattr(safety_obj, "add_variable_with_id"):
                return await safety_obj.add_variable_with_id(nid, qname, variant)
            return await safety_obj.add_variable(nid, qname, variant)

        async def _add_rw(key: str, node_id: str, browse_name: str, init_val: Any, vtype: ua.VariantType) -> None:
            var = await _create_var(node_id, browse_name, init_val, vtype)
            await var.set_writable(True)
            self._nodes[key] = var

        # Vision-system-written safety tags (fail-safe initial defaults)
        await _add_rw("system_ok", nodes_cfg.system_ok, "SystemOk", False, ua.VariantType.Boolean)
        await _add_rw("danger_intrusion", nodes_cfg.danger_intrusion, "DangerIntrusion", False, ua.VariantType.Boolean)
        await _add_rw("warning_intrusion", nodes_cfg.warning_intrusion, "WarningIntrusion", False, ua.VariantType.Boolean)
        await _add_rw("camera_fault", nodes_cfg.camera_fault, "CameraFault", True, ua.VariantType.Boolean)
        await _add_rw("heartbeat", nodes_cfg.heartbeat, "Heartbeat", False, ua.VariantType.Boolean)
        await _add_rw("persons_detected", nodes_cfg.persons_detected, "PersonsDetected", 0, ua.VariantType.Int32)
        await _add_rw("active_fault_code", nodes_cfg.active_fault_code, "ActiveFaultCode", 0, ua.VariantType.Int32)
        await _add_rw("last_cycle_ms", nodes_cfg.last_cycle_ms, "LastCycleMs", 0.0, ua.VariantType.Float)

        # PLC-computed supervisory outputs (read-only for external clients)
        plc_estop = await _create_var(
            f"ns={ns_idx};s=SafeZone.PlcEmergencyStop",
            "PlcEmergencyStop",
            True,
            ua.VariantType.Boolean,
        )
        plc_wd_fault = await _create_var(
            f"ns={ns_idx};s=SafeZone.PlcWatchdogFault",
            "PlcWatchdogFault",
            True,
            ua.VariantType.Boolean,
        )
        self._nodes["plc_emergency_stop"] = plc_estop
        self._nodes["plc_watchdog_fault"] = plc_wd_fault

        await server.start()
        self._server = server
        self._running = True
        self._watchdog_task = asyncio.create_task(self._watchdog_loop())
        logger.info("Mock OPC UA PLC server listening at %s (ns=%d)", self._config.endpoint, ns_idx)

    async def _watchdog_loop(self) -> None:
        """Simulates PLC TON watchdog logic supervising Heartbeat and fail-safe interlocks."""
        last_hb: Optional[bool] = None
        last_change_ts: Optional[float] = None

        while self._running:
            try:
                now = time.monotonic()
                hb = bool(await self._nodes["heartbeat"].read_value())
                system_ok = bool(await self._nodes["system_ok"].read_value())
                danger = bool(await self._nodes["danger_intrusion"].read_value())
                cam_fault = bool(await self._nodes["camera_fault"].read_value())

                if last_hb is None:
                    last_hb = hb
                elif hb != last_hb:
                    last_hb = hb
                    last_change_ts = now

                if last_change_ts is None:
                    # No heartbeat toggle seen yet -> fail-safe watchdog fault until handshake succeeds.
                    wd_fault = True
                else:
                    wd_fault = (now - last_change_ts) > self._watchdog_timeout

                estop = wd_fault or (not system_ok) or danger or cam_fault

                wd_dv = ua.DataValue(ua.Variant(wd_fault, ua.VariantType.Boolean))
                estop_dv = ua.DataValue(ua.Variant(estop, ua.VariantType.Boolean))
                if hasattr(self._nodes["plc_watchdog_fault"], "write_data_value"):
                    await self._nodes["plc_watchdog_fault"].write_data_value(wd_dv)
                    await self._nodes["plc_emergency_stop"].write_data_value(estop_dv)
                else:
                    await self._nodes["plc_watchdog_fault"].write_value(wd_dv)
                    await self._nodes["plc_emergency_stop"].write_value(estop_dv)
            except asyncio.CancelledError:
                break
            except Exception as exc:  # pragma: no cover - defensive runtime guard
                logger.debug("Mock PLC watchdog loop warning: %s", exc)

            await asyncio.sleep(0.05)

    async def read_state(self) -> Dict[str, Any]:
        """Read all current OPC UA tag values directly from the server address space."""
        if not self._nodes:
            return {}
        return {key: await node.read_value() for key, node in self._nodes.items()}

    async def stop(self) -> None:
        """Stop the watchdog loop and shut down the OPC UA server cleanly."""
        self._running = False
        if self._watchdog_task is not None:
            self._watchdog_task.cancel()
            try:
                await self._watchdog_task
            except asyncio.CancelledError:
                pass
            self._watchdog_task = None

        if self._server is not None:
            await self._server.stop()
            self._server = None
            logger.info("Mock OPC UA PLC server stopped.")

    async def __aenter__(self) -> "OpcUaMockPlcServer":
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.stop()


async def _run_standalone(config_path: str) -> None:
    cfg = load_config(config_path)
    stop_event = asyncio.Event()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:  # Windows
            pass

    async with OpcUaMockPlcServer(
        config=cfg.opcua,
        watchdog_timeout_seconds=cfg.safety.watchdog_timeout_seconds,
    ) as server:
        logger.info("Standalone Mock OPC UA PLC running. Press Ctrl+C to stop.")
        while not stop_event.is_set():
            state = await server.read_state()
            logger.info(
                "PLC State | E-Stop=%s | WD_Fault=%s | SystemOk=%s | Danger=%s | Warn=%s | CamFault=%s | Persons=%s",
                state.get("plc_emergency_stop"),
                state.get("plc_watchdog_fault"),
                state.get("system_ok"),
                state.get("danger_intrusion"),
                state.get("warning_intrusion"),
                state.get("camera_fault"),
                state.get("persons_detected"),
            )
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                continue


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logging.getLogger("asyncua").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description="SafeZone Industrial Mock OPC UA PLC Server")
    parser.add_argument(
        "--config",
        default="config/settings.yaml",
        help="Path to settings.yaml configuration file.",
    )
    args = parser.parse_args()
    asyncio.run(_run_standalone(args.config))


if __name__ == "__main__":
    main()
