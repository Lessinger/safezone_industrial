# SafeZone Industrial v0.1

## System Description
SafeZone Industrial is a Machine Vision-based safety monitoring prototype integrating logical interlocking with Programmable Logic Controllers (PLCs). It is engineered to act as a supplementary Safety Layer in robotic cells and restricted manufacturing zones.

The system utilizes real-time human pose estimation to detect intrusions within configurable polygonal zones, transmitting deterministic signals via industrial Ethernet protocols to trigger equipment shutdown in the event of an area violation or sensory integrity loss.

## Architecture and Technologies
* **Core Language:** Python 3.10+
* **Image Processing:** OpenCV
* **Neural Inference (Human Detection):** Google MediaPipe Pose (Focused on ankle tracking for higher positional accuracy relative to the factory floor).
* **Industrial Communication:** S7Comm via the `python-snap7` library (Compatible with Siemens S7-1200 and S7-1500 series).
* **Configuration Management:** Decoupled YAML files.

## Fail-Safe Features and Reliability

### 1. Spatial Intrusion Detection
Definition of the Region of Interest (ROI) via a graphical calibration interface. An intrusion instantly triggers the violation bit in the PLC's Data Block (DB).

### 2. Logical Safety Inertia (Persistence)
Implementation of a 2.0-second Off-Delay timer. If the algorithm temporarily loses target tracking within the restricted zone (due to partial occlusion by moving machinery), the alarm state persists, preventing hazardous equipment restarts.

### 3. Sensory Integrity Monitoring (Anti-Occlusion)
The system continuously monitors the Laplacian variance of the video stream. An abrupt drop in variance indicates focus loss, intentional lens blocking, or dirt obstruction. This event immediately triggers a critical fault bit (`camera_obstructed`), forcing the PLC to halt the manufacturing process.

### 4. Watchdog Timer (Heartbeat)
The Python script toggles a boolean bit (`heartbeat_bit`) at every processing cycle. The PLC is programmed to monitor this alternation. If network communication fails or the Edge Device process freezes for more than 1.5 seconds, the PLC assumes a Fail-Safe state and triggers an Emergency Stop.

## Directory Structure
```text
SafeZone-Industrial/
├── config/
│   └── settings.yaml          # System parameters (PLC IP, ROI, sensitivity)
├── src/
│   ├── main_vision_system.py  # Core inference and communication engine
│   ├── communication.py       # Driver module for S7Comm (Snap7)
│   └── calibration_tool.py    # GUI for zone coordinates definition
├── docs/
│   ├── TIA_PORTAL_SETUP.md    # PLC memory mapping instructions
│   └── FMEA_REPORT.md         # Failure Mode and Effects Analysis
├── requirements.txt           # Python environment dependencies
└── README.md                  # Main technical documentation (this file)
```

## Requirements and Installation

### Hardware and Network Prerequisites
1. Edge Device (Industrial PC, Jetson Nano, etc.) connected to the same subnet as the PLC.
2. Industrial camera or standard webcam (minimum recommended resolution: 720p).
3. Configured Siemens PLC. It is strictly mandatory to enable the **"Permit access with PUT/GET communication from remote partner"** option in the CPU protection properties within TIA Portal. Additionally, the target Data Block (default: DB1) must have **"Optimized block access"** disabled.

### Python Environment Setup
Using a virtual environment (venv) is recommended. Execute the following command in your terminal:
```bash
pip install -r requirements.txt
```

## Operation and Calibration Procedures

### Phase 1: Spatial Calibration
Before operation, the technician must define the physical boundaries of the restricted zone.
1. Execute the calibration tool: `python src/calibration_tool.py`
2. Use the mouse cursor to mark exactly 4 points on the camera feed, forming the risk area polygon.
3. Press the `S` key to save the coordinates to the `config/settings.yaml` file. Changes take effect on the next system startup.

### Phase 2: Continuous Operation
To begin continuous monitoring of the manufacturing cell:
1. Verify network connectivity with the PLC.
2. Execute the main engine: `python src/main_vision_system.py`
3. The system will establish the communication handshake (Watchdog) and begin evaluating each camera frame. Press `Q` on the display window to safely terminate the process.

### Phase 3: Demonstration Mode (Pre-Recorded Video)
The system supports the injection of local video files for FMEA simulation, regression testing, or technical portfolio presentations, maintaining deterministic time control (Framerate Sync).

To activate:
1. Place the video file (`.mp4`) in the project root directory.
2. Edit the `config/settings.yaml` file.
3. Change the `camera_source` parameter from `0` (integer for hardware index) to the exact filename (e.g., `"conveyor_test_01.mp4"`).
4. The system will process the video. Upon reaching the final frame, the algorithm will automatically rewind the video to the first frame (Infinite Loop), ensuring the Watchdog toggle to the PLC remains uninterrupted.

## Safety Disclaimer
This software is provided exclusively as an engineering Proof of Concept (PoC). Commercial AI-based Machine Vision systems, due to their probabilistic nature and reliance on optimal lighting conditions, do not replace certified industrial safety hardware (e.g., Laser Safety Scanners, Light Curtains, Safety Mats). This code does not carry SIL (Safety Integrity Level) or PL (Performance Level) certification according to IEC 61508 or ISO 13849 standards. Usage in real industrial machinery must be restricted to a secondary analytical layer for diagnostics and telemetry, and must not control primary Emergency Stop relays without validation from a certified Machine Safety Engineer.
