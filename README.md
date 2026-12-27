# Indian HDT Traffic Cut-In Risk Filter (Prototype)

A lightweight **YOLOv8s + ByteTrack** computer-vision prototype exploring one core challenge in **Indian ADAS** for **Heterogeneous Disordered Traffic (HDT)**: reducing noisy proximity false alarms without ignoring genuine closing-speed or lateral cut-in threats.

> **Motivation:** Inspired by research on Indian road safety and disordered traffic (such as VISTA Lab, IISc Bengaluru's *Indian ADAS* theme), this prototype compares a **naive proximity-box baseline** against a simple **TTC-proxy + ego braking corridor** filter with temporal persistence and cooldowns on real Indian mixed-traffic footage.

![Side-by-side Demo Preview](outputs/demo_preview.gif)

---

## Results: 3-way ablation (28.4 s, 426 frames @ 15 fps)

**Limitation:** this is monocular, uncalibrated video with no ground-truth labels, so TTC is only a bounding-box growth proxy and the figures below measure alert burden, not accuracy.

| Method | Active alert frames | Object-alert frames | Alert episodes (per min) |
|---|---:|---:|---:|
| Naive Proximity | 426 / 426 (100.0%) | 1,608 | 1 (2.11) |
| Corridor-Only | 424 / 426 (99.5%) | 1,525 | 1 (2.11) |
| Corridor + Kinematics | 359 / 426 (84.3%) | 738 | 8 (16.9) |

The corridor alone barely changes frame-level burden on this clip. Episodes are frame-level rising edges with a 12-frame cooldown, identical for all methods; an always-on alert counts as one episode, so fewer is not automatically better. Most kinematic alerts are `lateral_cutin`, not closing speed.

### Failure telemetry

| Stat | Value |
|---|---:|
| ByteTrack tracks lasting < 5 frames | 44.7% (96 / 215) |
| Per-track HIGH triggers with a single-frame height jump > 35% in the fit window | 1.6% (1 / 61) |
| Detections with confidence < 0.45 | 10.9% (466 / 4,274) |

- **Raw class detections (`yolov8s.pt`, COCO pretrained, `conf=0.30`):** `person` (1,671), `car` (1,509), `bus` (735), `motorcycle` (267), `truck` (90), `bicycle` (2).
- **Source clip:** Free Pexels Kolkata street video (`#32665228`), transcoded to `1280x720 @ 15 fps` (not redistributed in git; see Reproduction).

![3-way Ablation](outputs/alerts_comparison.png)

---

## Key Snapshots & Honest Failure Modes

![Key Snapshots and Failure Modes](outputs/failure_modes_grid.png)

Running an off-the-shelf COCO detector on Indian mixed traffic immediately surfaces why **clean, Indian-specific annotated datasets** are essential:

1. **Missing Indian vehicle classes (`auto_rickshaw`, e-rickshaw, handcart):** Pretrained COCO `yolov8s.pt` has no `auto_rickshaw` class — three-wheelers are either missed or intermittently labeled as `car`/`truck`.
2. **SUV / Utility-vehicle misclassification:** In the `t=0.5s` snapshot, a compact black SUV (Suzuki Jimny) is mislabeled as `truck #8`.
3. **Dense occlusion & ID churn:** In crowded frames (`t=6.3s`, 17 simultaneous tracked objects), overlapping scooters, pedestrians, and buses go with heavy track fragmentation (see the telemetry above).
4. **Monocular camera motion assumption:** Because this clip is a roadside/moving camera view rather than a calibrated ego-vehicle dashcam with IMU/odometry, bounding-box height growth rate is only a **monocular TTC proxy** — not true metric distance or relative velocity.

---

## How the Logic Works (`src/risk_logic.py`)

- **Naive Proximity:** ground-contact point in a broad lower box (`x` in [0.22, 0.78], `y` >= 0.48) with height ratio >= 0.12.
- **Corridor-Only:** trapezoidal corridor, height ratio >= 0.10, same persistence; no TTC or cut-in check.
- **Corridor + Kinematics:**
  - Closing: least-squares fit of log box height over up to 8 samples; `HIGH` needs growth >= 1 / 3.0 s and height ratio >= 0.13.
  - Cut-in: corridor entry or centreline crossing with enough lateral speed (remembered for 8 frames), or fast inward motion with growth.
  - 3-frame persistence with capped hysteresis; track state resets after a gap of more than 3 frames.

---

## Project Structure

```text
indian-hdt-cutin-adas/
├── src/
│   ├── risk_logic.py         # Baseline vs. HDT-aware TTC-proxy + corridor logic
│   └── run_pipeline.py       # YOLOv8s + ByteTrack runner, video/chart/CSV exporter
├── tests/
│   └── test_risk_logic.py    # pytest unit tests (9 tests)
├── outputs/
│   ├── alerts_comparison.png # 3-way ablation timeline and burden chart
│   ├── failure_modes_grid.png# 4-panel key snapshots & honest failure modes
│   ├── demo_preview.gif      # 6s side-by-side comparison preview
│   ├── events_log.csv        # Per-object telemetry log (1,986 rows)
│   └── metrics.json          # Machine-readable summary metrics
├── web/                      # Static results explorer (deployed on Vercel)
│   ├── index.html
│   └── assets/               # Copy of outputs/, refreshed by --sync-web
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
python src/run_pipeline.py --video data/sample_indian_traffic.mp4 --model yolov8s.pt --out-dir outputs --conf 0.30 --sync-web

# --sync-web copies outputs (except the MP4) into web/assets/; preview the page with:
python -m http.server -d web 8000
```

## Honest Limitations & Next Steps

- **No calibrated ego-vehicle dashcam dataset yet:** Evaluating on a fixed, calibrated dashcam clip (e.g., Indian Driving Dataset / IDD) with ego-speed logs would give true metric TTC.
- **No fine-tuning yet:** Fine-tuning YOLOv8 on annotated Indian classes (`auto_rickshaw`, `two_wheeler`, `bus`, `pedestrian`, `traffic_sign`) is the natural next step — directly motivating careful dataset curation and QA.
