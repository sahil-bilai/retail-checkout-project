# Retail Checkout Analytics

**Queue Length Estimation and Wait-Time Prediction Using Detection and Tracking**

CSCI 4220U — Computer Vision | Ontario Tech University
Sahil Bilai · Student ID: 100881460

---

## Overview

A real-time computer vision pipeline that monitors retail checkout queues from standard CCTV footage. It detects customers using **YOLOv8**, tracks them across frames with **SORT**, and analyses queue dynamics within a user-defined Region of Interest (ROI).

**What it measures:**
- Queue length (filtered and raw) over time
- Per-customer wait time via entry-to-exit timestamps
- Arrival rate, service rate, and queue growth trend
- Estimated wait time for a new arrival (Little's Law)

---

## Demo Output

| Annotated Video | Summary Plots |
|---|---|
| Bounding boxes with track IDs, ROI overlay, live stats panel | Queue over time, wait-time distribution, arrivals vs. departures, growth trend |

---

## Requirements

- Python 3.8+
- pip packages listed in `requirements.txt`

```bash
pip install -r requirements.txt
```

Key dependencies: `ultralytics`, `opencv-python`, `filterpy`, `scipy`, `matplotlib`, `pandas`

---

## Quick Start

**1. Get a video**

Use your own checkout-area footage, or download one:

```bash
pip install yt-dlp
yt-dlp -f "best[height<=720]" -o "data/checkout.mp4" "YOUTUBE_URL"
```

Or generate a synthetic test video (no download needed):

```bash
python setup_data.py --synthetic
```

**2. Run the pipeline**

```bash
# With interactive ROI selection (recommended for first run)
python main.py --video data/checkout.mp4 --select-roi

# With ROI from config.yaml (subsequent runs)
python main.py --video data/checkout.mp4

# Headless — no display window, just save outputs
python main.py --video data/checkout.mp4 --no-display
```

**3. View results**

All outputs are saved to `output/`:
- `output.avi` — annotated video
- `summary_plots.png` — 4-panel summary figure
- `queue_statistics.csv` — per-second statistics

---

## ROI Selection

When using `--select-roi`, a window opens on the first frame:

- **Left-click** to place polygon vertices around the queue area
- **Q** — confirm selection (minimum 3 points)
- **R** — reset and start over
- **C** — cancel

**Tips:**
- Exclude the cashier's workspace — only cover the customer-side area
- Use the bottom-centre of bounding boxes as the reference point (foot position)
- For overhead cameras, switch to `method="center"` in `main.py`

To save your ROI permanently so you don't re-select each run, your coordinates are automatically written to `config.yaml` after selection.

---

## Configuration

All parameters are in `config.yaml`:

| Parameter | Default | Description |
|---|---|---|
| `detector.model` | `yolov8n.pt` | YOLOv8 variant (n/s/m/l/x) |
| `detector.confidence` | `0.35` | Detection confidence threshold |
| `tracker.max_age` | `30` | Frames before a track is deleted |
| `tracker.min_hits` | `3` | Detections needed to confirm a track |
| `queue.min_dwell_time` | `0.5` | Seconds in ROI before counting as queuing |
| `queue.smoothing_window` | `10` | Frames for queue count smoothing |
| `roi.vertices` | `[[100,200],...]` | Polygon vertices in pixel coordinates |

---

## Project Structure

```
retail-checkout-analytics/
├── main.py                 # Main pipeline — run this
├── setup_data.py           # Download dataset or generate synthetic video
├── config.yaml             # All tunable parameters
├── requirements.txt        # Python dependencies
├── src/
│   ├── detector.py         # YOLOv8 person detection (HOG+SVM fallback)
│   ├── tracker.py          # SORT multi-object tracker (Kalman + Hungarian)
│   ├── roi.py              # ROI polygon management
│   ├── queue_analyzer.py   # Queue counting, wait-time, trend analysis
│   ├── visualizer.py       # Annotated video output + plots + CSV
│   └── utils.py            # Utility functions
├── report/
│   ├── report.tex          # LaTeX report (VCLab template)
│   ├── preamble.tex        # Template preamble
│   └── biblio.bib          # References
├── data/                   # Input videos (not committed)
└── output/                 # Results (not committed)
```

---

## How It Works

```
Video Frame
    │
    ▼
YOLOv8 Detection ──► bounding boxes [x1, y1, x2, y2, confidence]
    │
    ▼
SORT Tracker ──────► confirmed tracks [x1, y1, x2, y2, track_id]
    │
    ▼
ROI Queue Analyser ► entry/exit timestamps, dwell time, queue count
    │
    ▼
Output ────────────► annotated video, plots, CSV statistics
```

**Queue counting** uses a minimum dwell-time filter to exclude people walking past — only those who stand in the ROI for at least `min_dwell_time` seconds are counted.

**Wait time** is computed as `(exit_frame − entry_frame) / FPS` for each tracked customer that completes a full visit.

**Estimated wait** for a new arrival uses Little's Law: `L = λW` → `W = L / μ`, where `L` is current queue length and `μ` is the observed service rate.

---

## Switching to YOLOv8

The detector automatically uses YOLOv8 if `ultralytics` is installed, and falls back to HOG+SVM (OpenCV built-in) otherwise. To enable YOLOv8:

```bash
pip install ultralytics
```

No other code changes needed.

---

## References

- Bewley et al. (2016) — [SORT: Simple Online and Realtime Tracking](https://arxiv.org/abs/1602.00763)
- Jocher et al. (2023) — [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- Chen et al. (2012) — Feature Mining for Localised Crowd Counting, BMVC
- Little (1961) — A Proof for the Queuing Formula L = λW, Operations Research
