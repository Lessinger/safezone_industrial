# Failure Mode and Effects Analysis (FMEA) — SafeZone Industrial v0.2

This document evaluates primary hardware, vision, algorithmic, and communication failure modes in the **SafeZone Industrial v0.2** prototype (OPC UA + multi-person pose architecture) and maps each to its implemented engineering mitigation.

---

## Failure Modes Matrix

| ID | Subsystem | Failure Mode | Potential Safety Effect | Detection Mechanism | Implemented Mitigation | Residual Risk |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **FM-01** | Pose Inference | Multiple operators present; single-person detector locks onto person outside the zone | Missed intrusion inside danger zone (False Negative) | Multi-person inference across up to `max_persons` detections | Migrated from single-person `mp.solutions.pose` to pluggable multi-person backends (`YOLO-Pose` and `MediaPipe PoseLandmarker` with `num_poses > 1`). | Low (bounded by `max_persons` and camera FOV) |
| **FM-02** | Pose Inference | Operator ankles occluded by pallets, conveyors, or equipment | Floor projection loses feet and clears alarm prematurely | Keypoint confidence check (`min_keypoint_confidence`) | `ankles_with_fallback` policy cascades `ankles -> knees -> hips -> bbox bottom-center`; `full_body` mode evaluates upper-body landmarks as well. | Low–Medium |
| **FM-03** | Pose Inference | Operator reaches arms/torso into robotic cell while feet remain outside | Contact hazard with moving actuator without floor crossing | Upper-body landmark evaluation | Configurable `tracking_mode: "full_body"` checks wrists, elbows, shoulders, hips, knees, and ankles against all danger/warning polygons. | Low (when `full_body` is selected) |
| **FM-04** | Pose Inference | Momentary tracking dropout while operator is inside danger zone | Premature hazard reset / unexpected machinery restart | Monotonic off-delay timer in `SafetyEngine` | **Logical Safety Inertia (`off_delay_seconds: 2.0`)** latches `DangerIntrusion = TRUE` and `SystemOk = FALSE` for 2.0 s after last detection. | Low |
| **FM-05** | Optics / Camera | Lens dirt, defocus, hand/tape obstruction | Blind camera fails to observe cell | Laplacian variance (`min_laplacian_variance`) | Immediately sets `CameraFault = TRUE`, `SystemOk = FALSE`, and `ActiveFaultCode |= 1 (BLUR_OR_OCCLUDED)`. | Low |
| **FM-06** | Optics / Camera | Pitch-black lens cover with high-ISO sensor noise, or blinding glare | Laplacian variance remains artificially high despite zero visibility | Mean grayscale luminance bounds (`min_brightness`, `max_brightness`) | Triggers `TOO_DARK` (`2`) or `TOO_BRIGHT` (`4`) fault bits, forcing `SystemOk = FALSE`. | Low |
| **FM-07** | Video Pipeline | USB/RTSP camera freezes and repeats last sharp frame indefinitely | Stale scene treated as clear zone | Inter-frame absolute difference counter (`max_frozen_frames`) | Triggers `FROZEN_FRAME` (`8`) fault bit, forcing `CameraFault = TRUE` and `SystemOk = FALSE`. | Low |
| **FM-08** | Video Pipeline | Camera disconnected / frame capture error (`ret == False`) | No input frames | Frame validation in `OpticalIntegrityMonitor` | Triggers `CAMERA_DISCONNECTED` (`16`) fault bit and fails safe (`SystemOk = FALSE`). | Low |
| **FM-09** | Edge Compute / OS | Python process crash, OOM kill, or deadlock | Vision system stops updating PLC | PLC-side TON watchdog supervising `Heartbeat` alternation | If `Heartbeat` freezes for > `1.5 s`, PLC latches `PlcWatchdogFault = TRUE` and `PlcEmergencyStop = TRUE`. | Low |
| **FM-10** | Industrial Network | Ethernet cable unplugged, switch failure, or OPC UA session drop | Stale safety bits on PLC | PLC-side watchdog + client reconnect backoff | PLC watchdog trips E-Stop within `1.5 s`; client retries connection cleanly without crashing the vision engine. | Low |
| **FM-11** | OT Cybersecurity | Unauthorized network write to PLC memory (legacy PUT/GET risk) | Spoofed `SystemOk = TRUE` command | OPC UA Security Policies & X.509 certificates | Migrated from unauthenticated S7Comm to OPC UA supporting `Basic256Sha256_SignAndEncrypt` + username/password authentication. | Low (when TLS/auth enabled) |
| **FM-12** | Calibration | Camera resolution changes (e.g., 720p -> 1080p or demo MP4 mismatch) | Pixel-based ROI shifts off physical hazard area | Normalized coordinate validation (`[0.0, 1.0]`) | All zone polygons are stored normalized in `config/settings.yaml` and scaled dynamically per frame. | Low |
| **FM-13** | Graceful Shutdown | Operator presses `Q` or sends `SIGINT`/`SIGTERM` | Brief window before watchdog expires | `OpcUaSafetyClient.write_safe_shutdown()` | Explicitly writes `SystemOk = FALSE` and `CameraFault = TRUE` before closing the OPC UA session. | Very Low |

---

## Verification Coverage

All deterministic safety, integrity, and OPC UA watchdog failure modes above are covered by automated tests under `tests/`:
- `tests/test_integrity.py` (FM-05, FM-06, FM-07, FM-08)
- `tests/test_safety_engine.py` (FM-01, FM-02, FM-03, FM-04)
- `tests/test_config.py` & `tests/test_detectors.py` (FM-01, FM-12)
- `tests/test_opcua_integration.py` (FM-09, FM-10, FM-13)
