# Smart Video Surveillance & Threat Detection System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Django](https://img.shields.io/badge/Django-5.x-green.svg)](https://www.djangoproject.com/)
[![YOLO](https://img.shields.io/badge/YOLO-v11n%20%7C%20v8n-yellow.svg)](https://github.com/ultralytics/ultralytics)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-red.svg)](https://opencv.org/)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

An AI-driven **Smart CCTV Surveillance and Threat Detection System** designed to monitor live video feeds (laptop/USB webcams, Android IP Webcam, RTSP streams) and uploaded media files. Built with **Django**, **OpenCV**, and **Ultralytics YOLO (`yolo11n.pt`, `weapon_yolov8n.pt`, `fire_smoke_yolov8n.pt`)**, it combines real-time multi-threat detection, restricted-zone intrusion & loitering detection, opt-in object tracking, automated 5-second pre+post incident video clips, live analytics dashboards, and hot-reloadable AI threshold settings.

---

## Key Capabilities & Features

### 1. Person Detection & Multi-Person Handling
- **Model:** `yolo11n.pt` (COCO `person` class) at `480px`.
- **Complete-Person Geometry & Anti-Limb Filtering:** Rejects isolated hands/arms and low-confidence clutter.
- **Background-Person Preservation:** Smart NMS + containment deduplication (`IoU > 0.45`, or `containment > 0.75` only for fragments/similar-scale duplicates) keeps high-confidence background people visible even when framed inside a foreground person's bounding box.
- **Temporal Grace Period (`0.7s`):** Prevents bounding box flicker during blinks or momentary head tilts.

### 2. Opt-In Object Tracking & Motion Trails
- **Disabled by Default:** Controlled per camera via `object_tracking` (`Track: ON/OFF` button in the Multi-Camera Grid Manager and checkbox when adding a camera).
- **Clean Rendering:** When **OFF**, displays clean `Person 93%` / `INTRUDER 93%` boxes with no ID clutter or trails. When **ON**, assigns persistent IDs (`Person #1`, `INTRUDER #1`), filters stationary micro-jitter (`< 6px`), and renders a semi-transparent, tapered motion trail.

### 3. Restricted Zone Intrusion & Loitering Detection
- **Preset Sectors:** `right`, `left`, `center`, `corridor`, or `off`.
- **Interactive Drag-to-Draw Custom Zones:** Draw custom restricted boundaries directly over the live video feed in **Focus View**; coordinates normalize to `640×480` and persist via `/api/cameras/<id>/set-zone`.
- **Anatomical Anchor & Overlap Gating:** Confirms actual body overlap before raising an `UNAUTHORIZED INTRUSION` alert (`>= 2` consecutive detections on live feeds).
- **Suspicious Activity / Loitering:** Tracks per-occupant dwell time inside restricted zones. When dwell time exceeds the configurable threshold (default: `8s`), escalates to **amber reticle** (`LOITERING #1 [8s]`), alert banner, and dedicated `SUSPICIOUS LOITERING` incident logging.

### 4. Weapon Detection (Knife & Pistol)
- **Dual-Stage Global + Person-ROI Pipeline:** Runs `weapon_yolov8n.pt` on the full frame and zoomed crops around detected people (`+80px` horizontal, `+50px` vertical padding).
- **Knife Geometry & Tiered Confidence Gating:**
  - Allows diagonal close-up blades (`600 <= area <= 45,000px²`, `min_dim <= 180px`, `1.30 <= aspect <= 8.5`).
  - Uses tiered confidence relative to the configurable `weapon_conf` (default `0.30`): overlapping large box `>= 0.48`, overlapping small/medium `>= 0.42`, nearby `>= 0.50–0.55`, standalone `>= 0.62`. Blocks bulky low-confidence cushions/furniture while catching openly held blades.
- **Pistol Validation:** Compact handgun geometry (`800 <= area <= 11,000px²`, `max_dim <= 120px`, `aspect <= 1.85`).
- **Temporal Confirmation & Debounce:** Requires `2` consecutive hits on live feeds with a `10s` incident cooldown.

### 5. Fire & Smoke Hazard Detection
- **Dual-Stage Pipeline:** Runs `fire_smoke_yolov8n.pt` (global `480px` + Person-ROI zoom `384px` for small flames like matches/lighters).
- **Dual-Path Combustion Color Verification:** Rejects passive red towels, orange bags, wooden shelves, skin, and pillows unless the crop exhibits:
  - **Path A (Incandescent Core):** `>= 8%` pixels with `R > 235, G > 210, R >= B`, `p95(G) >= 225`, and `mean(R) - mean(B) >= 20`, **OR**
  - **Path B (Golden/Yellow-Orange Flame):** `>= 12%` pixels in HSV `H ∈ [10, 38], S >= 110, V >= 215`, `p95(G) >= 200`, `mean(R) >= 165`, and `mean(R) - mean(B) >= 45`.
- **Anti-Head/Hair Smoke Suppression:** Filters smoke proposals sitting directly atop a human's head/shoulders.
- **Temporal Confirmation:** Requires `3` consecutive detections on live feeds to eliminate single-frame false alarms.

### 6. Automated Evidence Snapshots & 5-Second Pre+Post Video Clips
- **Snapshots:** Saves annotated `.jpg` evidence frames to `backend/media/evidence/`.
- **True Pre + Post Incident Video (WebM / VP8):**
  - Maintains a rolling circular buffer at `~12 FPS` (`~2.5s` before the threat).
  - On threat trigger, captures the trigger frame and continues recording `~2.5s` during/after the threat, producing a **~5-second clip with the actual threat centered in the video**.
  - Encoded with OpenCV **`VP80` (`.webm`)** for native HTML5 `<video>` playback in Chrome, Edge, and Firefox, written atomically via `.tmp.webm` → `os.replace()`.
- **Dual-Mode Evidence Lightbox:** Play looping incident video clips or switch to the HD snapshot, with direct downloads and graceful fallback if a clip is still finalizing.
- **Clean Evidence Purging:** Deleting individual logs or clearing all logs removes both snapshot images and video clips from disk.

### 7. Live Dashboards, Analytics & AI Threshold Settings
- **Operations Dashboard (`/`):** Multi-camera **Grid View** / **Focus View**, live **System Health** (`online/total %`), live **Active Threat** count (including loitering), **Threat Analytics** line chart (`1h` / `24h` / `7d` / `30d`), and **Event Breakdown** donut chart — all powered by live database queries.
- **Analytics & Intelligence (`/analytics-dashboard`):** 6 responsive KPI cards (`Total Verified`, `Weapons`, `Intrusions`, `Fire & Smoke`, `Loitering`, `Peak Risk Sector`), camera sector filter, 4 Chart.js visualizations, and recent incident stream.
- **Incident Audit Logs (`/logs-dashboard`):** Filter by camera, inspect snapshot + `CLIP` evidence in lightbox, export to CSV, delete single records, or clear all history.
- **Media Upload Analysis (`/upload-dashboard`):** Upload recorded videos or static images for immediate offline AI analysis.
- **AI Thresholds & Recording Settings (`/settings-dashboard`):** Adjust and hot-reload all confidence gates, loitering dwell duration (`2–60s`), and total pre+post clip length (`3–10s`) live without restarting the server (persisted in `SystemSettings`), with 1-click **Reset Defaults**.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend** | Python 3.10+, Django 5.x |
| **Computer Vision & AI** | OpenCV (`cv2`), PyTorch, Ultralytics (`yolo11n.pt`, `weapon_yolov8n.pt`, `fire_smoke_yolov8n.pt`) |
| **Frontend** | HTML5, Vanilla CSS3 (Glassmorphism), Vanilla ES6 JavaScript, Canvas API, Web Audio API |
| **Data Visualization** | Chart.js 4.x, FontAwesome 6 |
| **Database** | SQLite (`backend/db.sqlite3`, PostgreSQL/MySQL compatible via Django ORM) |
| **Video Streaming / Clips** | Multipart MJPEG over HTTP, WebM (`VP80`) evidence clips |

---

## Project Structure

```text
SmartVideoSurveillance/
├── README.md
├── backend/
│   ├── manage.py
│   ├── requirements.txt
│   ├── db.sqlite3
│   ├── yolo11n.pt                 # Person detection model (included)
│   ├── weapon_yolov8n.pt          # Weapon (knife & pistol) model (included)
│   ├── fire_smoke_yolov8n.pt      # Optional D-Fire model (place locally if missing)
│   ├── config/
│   │   ├── settings.py
│   │   └── urls.py
│   ├── media/
│   │   └── evidence/              # Auto-generated snapshots (.jpg) & clips (.webm)
│   └── surveillance/
│       ├── camera_engine.py       # Capture, tracking, YOLO worker, filters, clip writer
│       ├── models.py              # Camera, SecurityIncident, SystemSettings
│       ├── views.py               # Page views & JSON APIs
│       ├── urls.py                # Route definitions
│       ├── migrations/            # 0001..0006
│       └── templates/surveillance/
│           ├── base.html
│           ├── login.html
│           ├── dashboard.html
│           ├── analytics_dashboard.html
│           ├── logs_dashboard.html
│           ├── upload_dashboard.html
│           └── settings_dashboard.html
└── docs/                          # Project requirements & documentation
```

---

## System Architecture

```mermaid
flowchart TD
    subgraph Capture & Rendering Layer
        Cam1[Camera 1 Capture Thread] --> Proc1[CameraProcessor 1]
        Cam2[Camera 2 Capture Thread] --> Proc2[CameraProcessor 2]
        Proc1 --> Render1[Render Loop @ ~25 FPS + Pre/Post Buffer]
        Proc2 --> Render2[Render Loop @ ~25 FPS + Pre/Post Buffer]
    end

    subgraph AI Inference Pipeline
        Proc1 -.-> Worker[SharedInferenceWorker - Round Robin]
        Proc2 -.-> Worker
        Worker --> YOLOPerson[YOLO11n Person @ 480px]
        Worker -. Cycle 0 .-> YOLOWeapon[Dual-Stage YOLOv8n Weapon]
        Worker -. Cycle 1 .-> YOLOFire[Dual-Stage YOLOv8n Fire/Smoke]
        YOLOPerson --> PersonFilter[Geometry, Background Preservation & NMS]
        YOLOWeapon --> WeaponFilter[Tiered Confidence & Geometry Filter]
        YOLOFire --> FireFilter[Combustion Spectrum & Anti-Head Smoke Filter]
        PersonFilter --> Sync[Lock Sync + Opt-In MOT Tracker]
        WeaponFilter --> Sync
        FireFilter --> Sync
        Sync -.-> Proc1
        Sync -.-> Proc2
    end

    subgraph Output & Persistence
        Render1 --> Stream[MJPEG /video_feed/<id>/]
        Render1 --> Snap[Snapshot .jpg + 5s Pre+Post .webm]
        Render1 --> DB[(SQLite: SecurityIncident & SystemSettings)]
        Stream --> Browser[Dashboard Web UI]
        DB --> Browser
    end
```

---

## Installation & Quick Start

### Prerequisites
- **Python 3.10+** (recommended: Python 3.10 or 3.11)
- A webcam, uploaded video file, RTSP CCTV camera, or Android phone running **IP Webcam**

### 1. Clone the Repository

```bash
git clone https://github.com/Sahil-2005/SmartVideoSurveillance.git
cd SmartVideoSurveillance/backend
```

### 2. Create & Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** `ultralytics` installs PyTorch and Pillow automatically. For CPU-only machines where you want a smaller PyTorch download, install `torch` from PyTorch's CPU index before running `pip install -r requirements.txt`.

### 4. Verify Model Weights

Check that these files exist in `backend/`:
- `yolo11n.pt` (required for person detection — auto-downloaded by Ultralytics if absent)
- `weapon_yolov8n.pt` (required for knife & pistol detection — included in repo)
- `fire_smoke_yolov8n.pt` *(optional/local)* — if not present in `backend/`, the app runs normally without crashing and logs `[InferenceWorker] Error loading fire/smoke model`; place your D-Fire YOLOv8n weights at `backend/fire_smoke_yolov8n.pt` to enable Fire & Smoke detection.

### 5. Apply Database Migrations & Run Checks

```bash
python manage.py migrate
python manage.py check
```

### 6. Start the Server

```bash
python manage.py runserver
```

Open **`http://127.0.0.1:8000/`** in your browser.

---

## Default Login Credentials

- **Username:** `admin`
- **Password:** `admin123`

*(Change these credentials in `backend/surveillance/views.py` before any public deployment.)*

---

## Usage Guide

### Adding a Camera (Webcam / Android Phone / RTSP)
1. Click **Camera Management** in the sidebar (or **Add Camera** in Quick Actions).
2. Switch to **Add Phone / Camera** and choose a preset:
   - **Laptop Webcam:** stream URL `0`
   - **Android Phone (IP Webcam):** install *IP Webcam* from Play Store, connect phone & laptop to the same Wi-Fi, tap *Start server*, and enter `http://<phone-ip>:8080/video`
   - **RTSP CCTV:** `rtsp://user:pass@<ip>:554/stream1`
3. Use **Probe Link** to test connectivity, toggle desired AI modules (including opt-in **Object Tracking**), and click **Add Camera & Start Stream**.

### Toggling Opt-In Object Tracking
- Open **Camera Management** in the sidebar and click **`Track: ON` / `Track: OFF`** on any camera.

### Drawing a Custom Restricted Zone
1. On the **Dashboard**, click **Focus** (or **Zone** on a camera tile).
2. Click the **Draw Zone** button beneath the feed.
3. Click and drag a rectangle over the restricted area and release — the zone saves immediately.

### Tuning Detection Sensitivity Live
1. Open **AI Thresholds** in the sidebar (`/settings-dashboard`).
2. Adjust sliders for Person, Weapon, Fire, Smoke, Intrusion Confidence, Loitering Seconds, and Clip Length (`3–10s`).
3. Click **Save & Apply Live** — changes apply immediately without restarting Django.

---

## Web Pages & API Endpoints

### Pages
| Route | Description |
| :--- | :--- |
| `/login/` | Operator login page |
| `/` | Live CCTV operations dashboard (Grid/Focus feeds, KPIs, live charts) |
| `/analytics-dashboard` | Full threat analytics (6 KPI cards, 4 charts, sector filter) |
| `/logs-dashboard` | Incident audit table with Evidence Lightbox, CSV export & purge |
| `/upload-dashboard` | Upload recorded videos/images for AI analysis |
| `/settings-dashboard` | Live AI threshold & clip-duration settings |

### Key API Endpoints
| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/video_feed` | `GET` | MJPEG stream of the primary active camera |
| `/video_feed/<camera_id>/` | `GET` | MJPEG stream for a specific camera ID |
| `/api/stats` | `GET` | Real-time telemetry (people, intruders, weapons, fire/smoke, loitering, cameras) |
| `/api/analytics?range=7d` | `GET` | Analytics JSON (`range`: `1h`, `24h`, `7d`, `30d`; optional `camera_id`) |
| `/api/settings` | `GET` / `POST` | Read, update & hot-reload `SystemSettings` (POST `{"action":"reset"}` resets defaults) |
| `/api/cameras` | `GET` | List all cameras with live stats and toggles |
| `/api/cameras/add` | `POST` | Add a new camera node |
| `/api/cameras/<id>/edit` | `POST` | Update camera settings (including `object_tracking`, `loitering_detection`) |
| `/api/cameras/<id>/toggle` | `POST` | Enable/disable a camera |
| `/api/cameras/<id>/delete` | `POST` | Stop and delete a camera |
| `/api/cameras/<id>/set-zone` | `POST` | Set preset or custom restricted zone coordinates |
| `/api/cameras/<id>/stats` | `GET` | Real-time stats for a single camera |
| `/api/cameras/test` | `POST` | Probe connectivity of a camera stream URL |
| `/api/upload` | `POST` | Upload a video or image file for analysis |
| `/api/clear-upload` | `POST` | Stop and clear uploaded media streams |
| `/api/delete-incident` | `POST` | Delete an incident record + its `.jpg` and `.webm` files |
| `/api/clear-all-incidents` | `POST` | Delete all incident records + evidence files |

---

## Troubleshooting

- **Chart timestamps show UTC instead of local time:**
  Update `TIME_ZONE` in `backend/config/settings.py` (e.g., `TIME_ZONE = 'Asia/Kolkata'`) and restart the server.
- **Evidence clip shows "Clip is still finalizing":**
  Post-incident clips record for ~2.5s after the threat triggers and take a few seconds to encode in the background (`.webm` VP8). Reopen the incident after a few seconds.
- **Fire/Smoke detection shows no alerts:**
  Ensure `backend/fire_smoke_yolov8n.pt` exists locally and that the flame passes combustion color checks (passive red towels and orange bags are intentionally rejected).
- **Webcam doesn't open on Windows:**
  Close any other app using the camera (Zoom, Teams, Camera app, or a second Django process). Verify `stream_url` is set to `0` (or `1` for an external USB webcam).
- **Slow frame rate on CPU:**
  Keep `torch.set_num_threads(2)` in `camera_engine.py`, disable unused AI toggles per camera, and avoid running more than 2–3 simultaneous high-res streams on dual-core CPUs.

---

## Author

<div align="left">
  <a href="https://github.com/Sahil-2005" target="_blank">
    <img src="https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white" alt="GitHub" />
  </a>
  <a href="https://www.linkedin.com/in/sahil-gawade-920a0a242/" target="_blank">
    <img src="https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn" />
  </a>
  <a href="mailto:gawadesahil.dev@gmail.com">
    <img src="https://img.shields.io/badge/Gmail-D14836?style=for-the-badge&logo=gmail&logoColor=white" alt="Gmail" />
  </a>
  <a href="https://leetcode.com/u/sahilgawade4321/" target="_blank">
    <img src="https://img.shields.io/badge/LeetCode-FFA116?style=for-the-badge&logo=LeetCode&logoColor=black" alt="LeetCode" />
  </a>
  <a href="https://sahil-gawade.vercel.app/" target="_blank">
    <img src="https://img.shields.io/badge/Portfolio-2563EB?style=for-the-badge&logo=Vercel&logoColor=white" alt="Portfolio" />
  </a>
</div>
