# Prithvi — AI Litter Detection System

**Smart Clean Campus** prototype for real-time litter detection using a USB webcam and YOLO object detection.

## What it is

Prithvi is a school STEM project that monitors a campus zone with a laptop webcam, runs AI object detection locally, and logs confirmed litter events to a SQLite database with snapshots. A web dashboard shows live detection, events, analytics, and settings.

**V1 uses a pretrained YOLO model (COCO classes)** mapped to litter-related categories. This is clearly labeled as a **prototype**. A custom litter-trained model can later be dropped into `models/` without changing the dashboard.

## Requirements

- Windows 10/11 laptop
- Python 3.11+
- USB webcam
- Internet (only once, to download Python packages and the YOLO model)

## Installation

Open PowerShell in the project folder:

```powershell
cd C:\Users\vivaa\Projects\prithvi
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

First run will auto-download `yolo11n.pt` into `models/` if missing.

## Running

```powershell
python run.py
```

Open the dashboard at:

**http://127.0.0.1:8000**

### Demo mode (no webcam)

If the webcam is unavailable, use a sample video:

1. Place a video at `data/demo/sample.mp4`
2. Run:

```powershell
python run.py --demo
```

If no demo video exists, the app will show a clear error explaining how to add one.

## Using the dashboard

- **Overview** — system, camera, and AI status; today's detections
- **Live Detection** — processed MJPEG stream with bounding boxes
- **Detection Events** — logged events with snapshots and status updates
- **Analytics** — charts from real SQLite data
- **Settings** — camera index, zone, thresholds, model path

## Connecting the webcam

Default camera index is `0`. If the wrong camera opens, change `CAMERA_INDEX` in `.env` or use the Settings page (try `0`, `1`, `2`).

## Changing the zone

Set `ZONE_NAME` in `.env` or choose a zone in **Settings** (e.g. Main Corridor, Canteen, Playground).

## Detection settings

| Setting | Default | Purpose |
|---------|---------|---------|
| `CONFIDENCE_THRESHOLD` | 0.45 | Minimum detection confidence |
| `MIN_CONSECUTIVE_FRAMES` | 3 | Frames before confirming an event |
| `EVENT_COOLDOWN_SECONDS` | 5 | Cooldown per object track |
| `PROCESS_EVERY_N_FRAMES` | 1 | Skip frames for faster CPU inference |

## Custom litter model (future)

1. Train a YOLO model on a litter dataset
2. Save weights to `models/your_litter_model.pt`
3. Set `MODEL_PATH=models/your_litter_model.pt` in `.env`
4. Restart the app

The system auto-detects custom litter class names and switches from prototype COCO mapping to direct litter classification.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Camera not opening | Check USB connection; try another `CAMERA_INDEX` |
| Black video stream | Close other apps using the webcam |
| Model download fails | Download `yolo11n.pt` manually into `models/` |
| Slow FPS | Increase `PROCESS_EVERY_N_FRAMES` to `2` or `3` |
| Too many events | Increase `MIN_CONSECUTIVE_FRAMES` or `EVENT_COOLDOWN_SECONDS` |
| Import errors | Activate venv and run `pip install -r requirements.txt` |

## Testing

```powershell
pytest tests/ -v
```

## Privacy

This system detects litter/objects only. It does **not** perform face recognition or identify people.

## Project structure

```
prithvi/
├── app/           # Backend (AI, camera, database, API)
├── frontend/      # Dashboard UI
├── data/          # SQLite DB and snapshots
├── models/        # YOLO model weights
├── tests/
├── run.py         # Start here
└── requirements.txt
```

## Limitations (V1 prototype)

- Uses generic COCO object classes, not a dedicated litter dataset
- CPU inference may be slower on older laptops
- Single camera supported
- No cloud sync or mobile app

## Next step for better accuracy

Collect campus litter images (bottles, wrappers, cups, paper), label them, fine-tune YOLO11n on that dataset, and replace `MODEL_PATH` with your custom weights.
