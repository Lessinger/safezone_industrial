# SafeZone Industrial v0.2

## System Description
**SafeZone Industrial** is a Machine Vision-based safety monitoring prototype integrating deterministic logical interlocking with industrial Programmable Logic Controllers (PLCs) over **OPC UA**. It is engineered to act as a supplementary Safety & Telemetry Layer in robotic cells and restricted manufacturing zones.

The system uses pluggable **multi-person human pose estimation** to detect intrusions across configurable **Warning** and **Danger** polygonal zones, continuously monitors optical/stream integrity, and publishes atomic fail-safe state snapshots via **OPC UA (`asyncua`)** to trigger speed reduction or equipment shutdown.

---

## What Changed in v0.2 (Migration & Detection Upgrades)
* **100% OPC UA Communication (`asyncua`):** Replaced legacy unauthenticated S7Comm (`python-snap7` PUT/GET) with standard industrial **OPC UA**, supporting atomic batch writes, reconnect backoff, TLS/X.509 security policies (`Basic256Sha256_SignAndEncrypt`), and a **built-in Mock OPC UA PLC Server** with PLC-side watchdog supervision for hardware-free testing.
* **Pluggable Multi-Person Pose Backends:** Supports both **Ultralytics YOLO-Pose** (`yolo_pose`, default) and the modern **MediaPipe PoseLandmarker Tasks API** (`mediapipe`, with `num_poses > 1`), plus a deterministic `mock` detector — all selectable via `config/settings.yaml`.
* **Improved Tracking Policies:** Configurable `tracking_mode`:
  * `ankles_with_fallback` *(default)*: Floor projection via ankles with automatic fallback to knees → hips → bounding-box bottom-center when legs are occluded by pallets or conveyors.
  * `full_body`: Monitors wrists, elbows, shoulders, hips, knees, and ankles to catch upper-body / arm reach into danger zones.
  * `ankles_only`: Strict ankle floor projection.
* **Multi-Zone Normalized ROIs:** Supports arbitrary $N \ge 3$ vertex polygons (including L-shaped cells) for both `warning` and `danger` zones, stored in resolution-independent normalized coordinates (`0.0`–`1.0`).
* **Hardened Sensory Integrity:** Combines **Laplacian variance** (blur/lens cover) with **luminance bounds** (pitch-black occlusion with high-ISO noise / blinding glare) and **frozen-frame detection** (stuck USB/RTSP streams).

---

## Architecture and Technologies
* **Core Language:** Python 3.10+
* **Image Processing:** OpenCV (`opencv-python`) & NumPy
* **Pluggable Neural Inference:**
  * `yolo_pose`: Ultralytics YOLO-Pose (`yolo11n-pose.pt`, multi-person COCO-17)
  * `mediapipe`: Google MediaPipe Tasks `PoseLandmarker` (multi-person BlazePose mapped to COCO-17)
  * `mock`: Deterministic synthetic operator generator for CI and hardware-free demos
* **Industrial Communication:** OPC UA via `asyncua` (compatible with Siemens S7-1200/S7-1500, Beckhoff TwinCAT, Codesys, and any standard OPC UA server)
* **Configuration Management:** Validated YAML (`config/settings.yaml`)

---

## Fail-Safe Features and Reliability

### 1. Multi-Zone Spatial Intrusion Detection (Warning & Danger)
Polygonal Regions of Interest ($N \ge 3$ vertices, normalized coordinates) are calibrated via `src/calibration_tool.py`:
* **Warning Zone (`WarningIntrusion`):** Signals operator proximity (e.g., request reduced robot speed or audible alert) while preserving `SystemOk = True`.
* **Danger Zone (`DangerIntrusion`):** Immediately drives `SystemOk = False` and `DangerIntrusion = True` on the PLC.

### 2. Positive Safety & Logical Safety Inertia (Off-Delay)
* **Positive Safety (`SystemOk`):** Remains `True` strictly when optical integrity is healthy and no danger state is active. On graceful shutdown (`Q` / `SIGINT`), the client explicitly writes `SystemOk = False` before disconnecting.
* **2.0-second Off-Delay Timer:** If pose tracking momentarily drops while an operator is inside a danger zone (e.g., partial occlusion by a moving robot arm), `DangerIntrusion` stays latched for `off_delay_seconds` (default `2.0 s`), preventing hazardous restarts.

### 3. Sensory Integrity Monitoring (Anti-Occlusion & Anti-Freeze)
Every frame is evaluated before pose inference (`src/integrity.py`):
* **Laplacian Variance** (`BLUR_OR_OCCLUDED = 1`): Detects defocus, dirt, or lens blocking.
* **Brightness Bounds** (`TOO_DARK = 2`, `TOO_BRIGHT = 4`): Detects dark cover (even with sensor noise) or blinding washout.
* **Frozen-Frame Counter** (`FROZEN_FRAME = 8`): Detects stuck camera/RTSP feeds repeating identical frames.
* **Capture Loss** (`CAMERA_DISCONNECTED = 16`): Detects read failures.

Any fault immediately sets `CameraFault = True`, `SystemOk = False`, and publishes the diagnostic `ActiveFaultCode` bitmask over OPC UA.

### 4. Watchdog Timer (Heartbeat)
The vision engine toggles `Heartbeat` (`Boolean`) on every cycle. The PLC (and the built-in Mock OPC UA PLC Server) monitors `Heartbeat` with a `1.5 s` timeout: if communication drops or the Edge process stalls, the PLC latches `PlcWatchdogFault = True` and triggers an Emergency Stop.

---

## Directory Structure
```text
safezone_industrial/
├── config/
│   └── settings.yaml              # Unified config (OPC UA, detector, integrity, normalized zones)
├── docs/
│   ├── OPC_UA_SETUP.md            # OPC UA tag map, TIA Portal setup, SCL watchdog & mock server guide
│   └── FMEA_REPORT.md             # Failure Mode and Effects Analysis (v0.2)
├── src/
│   ├── config.py                  # Typed YAML loader, validator, and zone persistence
│   ├── models.py                  # Domain models (Keypoint, PersonDetection, FaultCode, SafetySnapshot)
│   ├── integrity.py               # Optical integrity monitor (Laplacian + luminance + frozen-frame)
│   ├── safety_engine.py           # Multi-zone evaluation, keypoint policies, off-delay inertia
│   ├── detectors/
│   │   ├── base.py                # PoseDetector abstract interface
│   │   ├── yolo_pose.py           # Ultralytics YOLO-Pose multi-person backend
│   │   ├── mediapipe_pose.py      # MediaPipe PoseLandmarker (Tasks API) multi-person backend
│   │   └── mock_detector.py       # Synthetic detector for CI / hardware-free demos
│   ├── opcua/
│   │   ├── client.py              # Async OPC UA batch-write client & synchronous OpenCV bridge
│   │   └── mock_server.py         # Built-in Mock OPC UA PLC server with PLC-side watchdog
│   ├── main_vision_system.py      # Core real-time monitoring loop & industrial HUD
│   └── calibration_tool.py        # Interactive multi-zone N-vertex polygon calibration GUI
├── tests/                         # Unit & live OPC UA integration test suite (pytest)
├── pyproject.toml                 # Project metadata & pytest configuration
├── requirements.txt               # Python environment dependencies
└── README.md                      # Main technical documentation (this file)
```

---

## Installation

Using a virtual environment (`venv`) is recommended:
```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **Tip (Lightweight Install):** If you only plan to use one pose backend, you can install only `ultralytics` (for `yolo_pose`) or only `mediapipe` (for `mediapipe`). For `mediapipe`, download `pose_landmarker_lite.task` (or `full`) and place it at the path configured in `detection.mediapipe.model_path`.

---

## Operation and Calibration Procedures

### Phase 1: Multi-Zone Spatial Calibration
Define or edit `warning` and `danger` polygons ($N \ge 3$ vertices) over your camera or demo video:
```bash
python -m src.calibration_tool --config config/settings.yaml
```
* **Left Click:** Add vertex to active zone
* **Right Click / `U`:** Undo last vertex
* **`Tab`:** Switch active zone (`warning` / `danger`)
* **`N`:** Create a new zone
* **`C`:** Clear active zone
* **`S`:** Save normalized coordinates (`0.0`–`1.0`) to `config/settings.yaml`
* **`Q` / `Esc`:** Exit without saving

### Phase 2: Continuous Operation (OPC UA)
1. Configure `opcua` in `config/settings.yaml`:
   * Keep `use_mock_server: true` to run immediately with the built-in simulated OPC UA PLC.
   * Set `use_mock_server: false` and update `endpoint`, `security_policy`, and `nodes` to connect to a real PLC (see [docs/OPC_UA_SETUP.md](docs/OPC_UA_SETUP.md)).
2. Launch the vision engine:
```bash
python -m src.main_vision_system --config config/settings.yaml
```
Press **`Q`** on the display window (or `Ctrl+C`) to trigger a clean fail-safe shutdown (`SystemOk = False`).

### Phase 3: Quick Hardware-Free Demo & Testing
Run an end-to-end headless smoke test with the embedded Mock OPC UA PLC server, synthetic video feed, and mock pose detector:
```bash
python -m src.main_vision_system --backend mock --synthetic-video --headless --max-frames 30
```

Or launch the standalone Mock OPC UA PLC server (inspectable with UaExpert at `opc.tcp://127.0.0.1:4840/safezone/server/`):
```bash
python -m src.opcua.mock_server --config config/settings.yaml
```

### Phase 4: Pre-Recorded Video Mode (FMEA / Portfolio)
1. Set `camera.source` in `config/settings.yaml` to your local `.mp4` path (or pass `--source path/to/video.mp4`).
2. With `loop_video: true` and `framerate_sync: true`, the video loops continuously at its native framerate while keeping the OPC UA `Heartbeat` alive.

---

## Running Automated Tests
```bash
pytest -v
```
The suite runs unit tests for configuration validation, optical integrity, multi-person & multi-zone safety logic, pluggable detectors, and live `asyncua` client ↔ mock PLC server integration (including watchdog expiration and E-Stop latching).

---

## Safety Disclaimer
This software is provided exclusively as an engineering Proof of Concept (PoC). Commercial AI-based Machine Vision systems, due to their probabilistic nature and reliance on lighting and camera visibility, do not replace certified industrial safety hardware (e.g., Laser Safety Scanners, Light Curtains, Safety Mats). This code does not carry SIL (Safety Integrity Level) or PL (Performance Level) certification according to IEC 61508 or ISO 13849 standards. Usage in real industrial machinery must be restricted to a secondary analytical layer for diagnostics and telemetry, and must not control primary Emergency Stop relays without validation from a certified Machine Safety Engineer.
