"""Asynchronous OPC UA safety client and thread-safe synchronous bridge."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from asyncua import Client, ua

from src.config import OpcUaConfig
from src.models import SafetySnapshot
from src.opcua.mock_server import OpcUaMockPlcServer

logger = logging.getLogger(__name__)


def _data_value(value: Any, variant_type: ua.VariantType) -> ua.DataValue:
    """Create a DataValue without client SourceTimestamp/StatusCode.

    Siemens S7-1200/S7-1500 OPC UA servers reject Write requests containing
    client-supplied timestamps with BadWriteNotSupported. Omitting timestamps
    ensures compatibility across both TIA Portal and standard OPC UA servers.
    """
    return ua.DataValue(ua.Variant(value, variant_type))


class OpcUaSafetyClient:
    """Industrial OPC UA client publishing deterministic SafeZone states via batch writes."""

    def __init__(self, config: OpcUaConfig) -> None:
        self._config = config
        self._client: Optional[Client] = None
        self._nodes: List[Any] = []
        self._connected: bool = False
        self._last_connect_attempt: float = 0.0

    @property
    def connected(self) -> bool:
        return self._connected

    async def connect(self) -> bool:
        """Connect to the configured OPC UA server and resolve target NodeIds."""
        self._last_connect_attempt = time.monotonic()
        client = Client(
            url=self._config.endpoint,
            timeout=self._config.timeout_seconds,
        )

        if self._config.security_policy != "None":
            policy_mode = self._config.security_policy.replace("_", ",")
            security_string = (
                f"{policy_mode},{self._config.certificate_path},{self._config.private_key_path}"
            )
            await client.set_security_string(security_string)

        if self._config.username:
            client.set_user(self._config.username)
            client.set_password(self._config.password)

        try:
            await client.connect()
            nodes_cfg = self._config.nodes
            self._nodes = [
                client.get_node(ua.NodeId.from_string(nodes_cfg.system_ok)),
                client.get_node(ua.NodeId.from_string(nodes_cfg.danger_intrusion)),
                client.get_node(ua.NodeId.from_string(nodes_cfg.warning_intrusion)),
                client.get_node(ua.NodeId.from_string(nodes_cfg.camera_fault)),
                client.get_node(ua.NodeId.from_string(nodes_cfg.heartbeat)),
                client.get_node(ua.NodeId.from_string(nodes_cfg.persons_detected)),
                client.get_node(ua.NodeId.from_string(nodes_cfg.active_fault_code)),
                client.get_node(ua.NodeId.from_string(nodes_cfg.last_cycle_ms)),
            ]
            self._client = client
            self._connected = True
            logger.info("Connected to OPC UA server at %s", self._config.endpoint)
            return True
        except Exception as exc:
            logger.warning("Failed to connect to OPC UA server (%s): %s", self._config.endpoint, exc)
            try:
                await client.disconnect()
            except Exception:
                pass
            self._connected = False
            self._client = None
            self._nodes = []
            return False

    async def ensure_connected(self) -> bool:
        """Ensure an active session, respecting reconnect backoff on transient network faults."""
        if self._connected and self._client is not None:
            return True
        now = time.monotonic()
        if (now - self._last_connect_attempt) < self._config.reconnect_interval_seconds:
            return False
        return await self.connect()

    async def _batch_write(self, data_values: List[ua.DataValue]) -> None:
        assert self._client is not None
        if hasattr(self._client, "write_data_values"):
            await self._client.write_data_values(self._nodes, data_values)
        else:
            await self._client.write_values(self._nodes, data_values)

    async def publish(self, snapshot: SafetySnapshot) -> bool:
        """Atomically write all safety tags to the PLC in a single OPC UA Write service call."""
        if not await self.ensure_connected():
            return False

        values = [
            _data_value(snapshot.system_ok, ua.VariantType.Boolean),
            _data_value(snapshot.danger_intrusion, ua.VariantType.Boolean),
            _data_value(snapshot.warning_intrusion, ua.VariantType.Boolean),
            _data_value(snapshot.camera_fault, ua.VariantType.Boolean),
            _data_value(snapshot.heartbeat, ua.VariantType.Boolean),
            _data_value(int(snapshot.persons_detected), ua.VariantType.Int32),
            _data_value(int(snapshot.active_fault_code), ua.VariantType.Int32),
            _data_value(float(snapshot.last_cycle_ms), ua.VariantType.Float),
        ]

        try:
            await self._batch_write(values)
            return True
        except Exception as exc:
            logger.error("OPC UA batch write failed: %s. Marking session disconnected.", exc)
            await self._force_close()
            return False

    async def write_safe_shutdown(self) -> None:
        """Explicitly set SystemOk=False before disconnecting on graceful termination."""
        if not self._connected or self._client is None:
            return
        try:
            shutdown_values = [
                _data_value(False, ua.VariantType.Boolean),   # SystemOk = False
                _data_value(False, ua.VariantType.Boolean),   # DangerIntrusion
                _data_value(False, ua.VariantType.Boolean),   # WarningIntrusion
                _data_value(True, ua.VariantType.Boolean),    # CameraFault = True (offline)
                _data_value(False, ua.VariantType.Boolean),   # Heartbeat frozen
                _data_value(0, ua.VariantType.Int32),         # PersonsDetected
                _data_value(0, ua.VariantType.Int32),         # ActiveFaultCode
                _data_value(0.0, ua.VariantType.Float),       # LastCycleMs
            ]
            await self._batch_write(shutdown_values)
        except Exception as exc:
            logger.debug("Safe shutdown write skipped: %s", exc)

    async def disconnect(self) -> None:
        """Write fail-safe shutdown state and cleanly close the OPC UA session."""
        await self.write_safe_shutdown()
        await self._force_close()

    async def _force_close(self) -> None:
        client = self._client
        self._connected = False
        self._client = None
        self._nodes = []
        if client is not None:
            try:
                await client.disconnect()
            except Exception:
                pass


class OpcUaSyncBridge:
    """Runs the asyncua client (and optional embedded mock PLC server) on a background loop.

    Keeps the main OpenCV UI/inference thread completely synchronous while preserving
    non-blocking asyncio OPC UA I/O.
    """

    def __init__(
        self,
        config: OpcUaConfig,
        watchdog_timeout_seconds: float = 1.5,
    ) -> None:
        self._config = config
        self._watchdog_timeout = watchdog_timeout_seconds
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._mock_server: Optional[OpcUaMockPlcServer] = None
        self._client = OpcUaSafetyClient(config)
        self._started = False

    @property
    def connected(self) -> bool:
        return self._client.connected

    def start(self) -> None:
        """Start background asyncio loop, optional mock server, and OPC UA client."""
        if self._started:
            return

        ready = threading.Event()
        errors: List[BaseException] = []

        def _thread_main() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            try:
                loop.run_until_complete(self._async_start())
            except BaseException as exc:
                errors.append(exc)
            finally:
                ready.set()

            if not errors:
                loop.run_forever()
            loop.close()

        self._thread = threading.Thread(target=_thread_main, name="opcua-bridge", daemon=True)
        self._thread.start()
        ready.wait(timeout=15.0)
        if errors:
            raise errors[0]
        self._started = True

    async def _async_start(self) -> None:
        if self._config.use_mock_server:
            self._mock_server = OpcUaMockPlcServer(
                config=self._config,
                watchdog_timeout_seconds=self._watchdog_timeout,
            )
            await self._mock_server.start()
        await self._client.connect()

    def publish(self, snapshot: SafetySnapshot, timeout: float = 1.0) -> bool:
        """Synchronously publish a SafetySnapshot over OPC UA."""
        if not self._started or self._loop is None:
            return False
        fut = asyncio.run_coroutine_threadsafe(self._client.publish(snapshot), self._loop)
        try:
            return bool(fut.result(timeout=timeout))
        except Exception as exc:
            logger.warning("OPC UA publish timed out or failed: %s", exc)
            return False

    def get_mock_plc_state(self, timeout: float = 1.0) -> Optional[Dict[str, Any]]:
        """Read PLC supervisory state when running with the embedded mock server."""
        if not self._started or self._loop is None or self._mock_server is None:
            return None
        fut = asyncio.run_coroutine_threadsafe(self._mock_server.read_state(), self._loop)
        try:
            return fut.result(timeout=timeout)
        except Exception:
            return None

    def stop(self) -> None:
        """Gracefully disconnect the client, stop the mock server, and join the thread."""
        if not self._started or self._loop is None:
            return
        self._started = False

        async def _async_stop() -> None:
            await self._client.disconnect()
            if self._mock_server is not None:
                await self._mock_server.stop()
                self._mock_server = None

        try:
            fut = asyncio.run_coroutine_threadsafe(_async_stop(), self._loop)
            fut.result(timeout=5.0)
        except Exception as exc:
            logger.debug("Error during OPC UA bridge shutdown: %s", exc)
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            if self._thread is not None:
                self._thread.join(timeout=5.0)
                self._thread = None
            self._loop = None
