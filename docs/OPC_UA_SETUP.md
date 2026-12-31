# OPC UA PLC Integration Guide (SafeZone Industrial v0.2)

This guide explains how to connect **SafeZone Industrial** to an industrial OPC UA Server — such as a **Siemens S7-1200 / S7-1500 (TIA Portal)**, Beckhoff TwinCAT, Codesys, or the built-in **Mock OPC UA PLC Server** — replacing legacy unauthenticated S7Comm (PUT/GET) communication.

---

## 1. OPC UA Information Model (Tag Map)

SafeZone Industrial writes all 8 telemetry/safety variables atomically in a **single OPC UA `Write` service request** per vision cycle (without client `SourceTimestamp`, ensuring compatibility with Siemens TIA Portal OPC UA servers).

| Config Key (`opcua.nodes`) | Default Mock NodeId | DataType | Access | Fail-Safe Semantics |
| :--- | :--- | :--- | :--- | :--- |
| `system_ok` | `ns=2;s=SafeZone.SystemOk` | `Boolean` | Read/Write | **Positive Safety**: `TRUE` strictly when camera is healthy and no danger state/inertia is active. |
| `danger_intrusion` | `ns=2;s=SafeZone.DangerIntrusion` | `Boolean` | Read/Write | `TRUE` when any operator violates a `danger` zone or during the 2.0 s off-delay inertia. |
| `warning_intrusion` | `ns=2;s=SafeZone.WarningIntrusion` | `Boolean` | Read/Write | `TRUE` when any operator enters an outer `warning` zone (slowdown / audible alert). |
| `camera_fault` | `ns=2;s=SafeZone.CameraFault` | `Boolean` | Read/Write | `TRUE` on blur/occlusion, darkness, glare, frozen stream, or camera disconnect. |
| `heartbeat` | `ns=2;s=SafeZone.Heartbeat` | `Boolean` | Read/Write | Toggles (`TRUE`/`FALSE`) on every processing cycle for PLC watchdog supervision. |
| `persons_detected` | `ns=2;s=SafeZone.PersonsDetected` | `Int32` | Read/Write | Number of detected people in the current frame (SCADA/telemetry). |
| `active_fault_code` | `ns=2;s=SafeZone.ActiveFaultCode` | `Int32` | Read/Write | Bitmask: `0=OK`, `1=BLUR/OCCLUDED`, `2=TOO_DARK`, `4=TOO_BRIGHT`, `8=FROZEN`, `16=DISCONNECTED`. |
| `last_cycle_ms` | `ns=2;s=SafeZone.LastCycleMs` | `Float` | Read/Write | Vision + safety cycle latency in milliseconds. |

> **Mock PLC Supervisory Tags (Read-Only):** When using the built-in mock server (`src/opcua/mock_server.py`), two additional PLC-computed nodes are exposed for verification:
> - `ns=2;s=SafeZone.PlcWatchdogFault` (`Boolean`)
> - `ns=2;s=SafeZone.PlcEmergencyStop` (`Boolean`)

---

## 2. Siemens TIA Portal (S7-1500 / S7-1200) Setup

1. **Enable OPC UA Server on the CPU:**
   - Open **Device Configuration → Properties → OPC UA → Server → General**.
   - Check **Activate OPC UA server**.
   - Note the endpoint URL (default: `opc.tcp://<PLC_IP>:4840`).
2. **Configure Security Policies (Recommended for Production):**
   - Under **OPC UA → Server → Security**, enable **`Basic256Sha256 - Sign & Encrypt`** (disable `None` in production).
   - Import the Edge Device client X.509 certificate into the PLC's **Trusted Clients** store.
   - Optionally enable Username/Password authentication and set credentials in `config/settings.yaml` (or via environment/secret injection).
3. **Create the Safety Interface Data Block (`DB_SafeZone`):**
   - Create a Global DB named `DB_SafeZone` (optimized block access **can remain enabled** under OPC UA!).
   - Add the 8 tags matching the table above and ensure **"Accessible from HMI/OPC UA"** and **"Writable from HMI/OPC UA"** are checked.
   - In TIA Portal, standard DB NodeIds follow the pattern:
     ```yaml
     opcua:
       use_mock_server: false
       endpoint: "opc.tcp://192.168.0.10:4840"
       security_policy: "Basic256Sha256_SignAndEncrypt"
       certificate_path: "certs/edge_client.der"
       private_key_path: "certs/edge_client_key.pem"
       nodes:
         system_ok: 'ns=3;s="DB_SafeZone"."SystemOk"'
         danger_intrusion: 'ns=3;s="DB_SafeZone"."DangerIntrusion"'
         warning_intrusion: 'ns=3;s="DB_SafeZone"."WarningIntrusion"'
         camera_fault: 'ns=3;s="DB_SafeZone"."CameraFault"'
         heartbeat: 'ns=3;s="DB_SafeZone"."Heartbeat"'
         persons_detected: 'ns=3;s="DB_SafeZone"."PersonsDetected"'
         active_fault_code: 'ns=3;s="DB_SafeZone"."ActiveFaultCode"'
         last_cycle_ms: 'ns=3;s="DB_SafeZone"."LastCycleMs"'
     ```

---

## 3. Recommended PLC Watchdog & Interlock Logic (Structured Text / SCL)

```iecst
// Detect Heartbeat transition (rising or falling edge)
#hbChanged := "DB_SafeZone"."Heartbeat" <> #prevHeartbeat;
#prevHeartbeat := "DB_SafeZone"."Heartbeat";

// TON Watchdog: trips if Heartbeat stops toggling for > 1.5s
#tonWatchdog(IN := NOT #hbChanged, PT := T#1500ms);
#watchdogFault := #tonWatchdog.Q;

// Positive-safety interlock: cell is permitted to run ONLY when all conditions hold
#safeZonePermit :=
    "DB_SafeZone"."SystemOk"
    AND NOT "DB_SafeZone"."DangerIntrusion"
    AND NOT "DB_SafeZone"."CameraFault"
    AND NOT #watchdogFault;

// Optional reduced-speed request when operator enters the outer Warning zone
#requestReducedSpeed := "DB_SafeZone"."WarningIntrusion" AND #safeZonePermit;
```

---

## 4. Testing Without a Physical PLC (Built-In Mock Server)

### Embedded Mode (Default)
Keep `opcua.use_mock_server: true` in `config/settings.yaml`. Running `src/main_vision_system.py` automatically launches the local OPC UA server and displays live `MockPLC E-Stop` state on the HUD.

### Standalone Mode (Inspect with UaExpert / External Tools)
Start the mock PLC in one terminal:
```bash
python -m src.opcua.mock_server --config config/settings.yaml
```
Then set `opcua.use_mock_server: false` in `config/settings.yaml` and run the vision system in another terminal (or browse `opc.tcp://127.0.0.1:4840/safezone/server/` with UaExpert).
