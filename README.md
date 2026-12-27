# Indian HDT Traffic Cut-In Risk Filter (Prototype)

A lightweight **YOLOv8s + ByteTrack** computer-vision prototype exploring one core challenge in **Indian ADAS** for **Heterogeneous Disordered Traffic (HDT)**: reducing noisy proximity false alarms without ignoring genuine closing-speed or lateral cut-in threats.

> **Motivation:** Inspired by research on Indian road safety and disordered traffic (such as VISTA Lab, IISc Bengaluru's *Indian ADAS* theme), this prototype compares a **naive proximity-box baseline** against a simple **TTC-proxy + ego braking corridor** filter with temporal persistence and cooldowns on real Indian mixed-traffic footage.

![Side-by-side Demo Preview](outputs/demo_preview.gif)

---

## Results on Real Indian Mixed-Traffic Clip (28.4 s, 426 frames @ 15 fps)

| Metric | Naive Proximity (Baseline) | HDT-Aware Filter (TTC-Proxy + Corridor) | Change |
|---|---:|---:|---:|
| Active Alert Frames | `426 / 426` (**100.0%**) | `325 / 426` (**76.3%**) | **-23.7%** |
| Alerting Object-Frames | `1,608` | `566` | **-64.8%** |

- **Raw class detections (`yolov8s.pt`, COCO pretrained, `conf=0.30`):** `person` (1,671), `car` (1,509), `bus` (735), `motorcycle` (267), `truck` (90), `bicycle` (2).
- **Source clip:** Free Pexels Kolkata street video (`#32665228`), transcoded to `1280x720 @ 15 fps` (not redistributed in git; see Reproduction).

![Alert Timeline and Burden Comparison](outputs/alerts_comparison.png)

---

## Key Snapshots & Honest Failure Modes

![Key Snapshots and Failure Modes](outputs/failure_modes_grid.png)

Running an off-the-shelf COCO detector on Indian mixed traffic immediately surfaces why **clean, Indian-specific annotated datasets** are essential:

1. **Missing Indian vehicle classes (`auto_rickshaw`, e-rickshaw, handcart):** Pretrained COCO `yolov8s.pt` has no `auto_rickshaw` class — three-wheelers are either missed or intermittently labeled as `car`/`truck`.
2. **SUV / Utility-vehicle misclassification:** In the `t=0.4s` snapshot, a compact black SUV (Suzuki Jimny) is mislabeled as `truck #8`.
3. **Dense occlusion & ID churn:** In crowded frames (`t=6.3s`, 17 simultaneous tracked objects), overlapping scooters, pedestrians, and buses cause brief track switches and noisy bounding-box growth spikes.
4. **Monocular camera motion assumption:** Because this clip is a roadside/moving camera view rather than a calibrated ego-vehicle dashcam with IMU/odometry, bounding-box height growth rate is only a **monocular TTC proxy** — not true metric distance or relative velocity.

---

## How the Logic Works (`src/risk_logic.py`)

- **Baseline (`evaluate_naive_proximity`):** Flags any road object whose ground-contact point `(cx, y2)` enters a broad lower box (`x ∈ [0.22, 0.78]`, `y ≥ 0.48`) with height ratio `≥ 0.12`. In dense Indian traffic this stays stuck **ON 100% of the time**.
- **HDT-Aware Filter (`HDTCutInEvaluator`):**
  - Narrow **trapezoidal ego braking corridor** (wider near bumper, narrower at horizon).
  - **Closing-rate TTC proxy:** relative bounding-box height growth rate `(h - h_prev) / (h_prev * dt)`.
  - **Lateral cut-in trigger:** tracks crossing inward into the ego corridor above a lateral velocity threshold.
  - **Persistence & cooldown:** requires `3` consecutive risky frames before activating `HIGH` and enforces a per-track cooldown to suppress single-frame detector jitter.

---

## Project Structure

```text
indian-hdt-cutin-adas/
├── src/
│   ├── risk_logic.py         # Baseline vs. HDT-aware TTC-proxy + corridor logic
│   └── run_pipeline.py       # YOLOv8s + ByteTrack runner, video/chart/CSV exporter
├── tests/
│   └── test_risk_logic.py    # pytest unit tests (4/4 passing)
├── outputs/
│   ├── alerts_comparison.png # Frame timeline + apples-to-apples alert burden chart
│   ├── failure_modes_grid.png# 4-panel key snapshots & honest failure modes
│   ├── demo_preview.gif      # 6s side-by-side comparison preview
│   ├── events_log.csv        # Per-object telemetry log (1,652 rows)
│   └── metrics.json          # Machine-readable summary metrics
└── requirements.txt
```

## Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Run unit tests
pytest -v tests/

# Place any landscape Indian traffic clip at data/sample_indian_traffic.mp4
python src/run_pipeline.py --video data/sample_indian_traffic.mp4 --model yolov8s.pt --out-dir outputs --conf 0.30
```

## Honest Limitations & Next Steps

- **No calibrated ego-vehicle dashcam dataset yet:** Evaluating on a fixed, calibrated dashcam clip (e.g., Indian Driving Dataset / IDD) with ego-speed logs would give true metric TTC.
- **No fine-tuning yet:** Fine-tuning YOLOv8 on annotated Indian classes (`auto_rickshaw`, `two_wheeler`, `bus`, `pedestrian`, `traffic_sign`) is the natural next step — directly motivating careful dataset curation and QA.
