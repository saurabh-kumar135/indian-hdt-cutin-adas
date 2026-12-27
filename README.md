# Indian HDT Traffic Cut-In Risk Filter (Prototype)

A lightweight **YOLOv8s + ByteTrack** computer-vision prototype exploring how corridor and kinematic filters change proximity alert burden in **Indian Heterogeneous Disordered Traffic (HDT)**.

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

1. **COCO vs. India-specific vehicle taxonomies:** Pretrained COCO `yolov8s.pt` has no `Three-wheeler` / `auto-rickshaw`, `LCV`, or `Tempo-traveller` classes — three-wheelers are either missed or intermittently labeled as `car`/`truck`. India-specific datasets such as **IISc's [UVH-26](https://huggingface.co/datasets/iisc-aim/UVH-26)** ([arXiv:2511.02563](https://arxiv.org/abs/2511.02563), `CC-BY-4.0`, 26,646 Bengaluru *Safe City* CCTV frames, ≈1.8M boxes across 14 Indian vehicle classes) directly address this taxonomy gap.
2. **SUV / Utility-vehicle misclassification:** In the `t=0.5s` snapshot, a compact black SUV (Suzuki Jimny) is mislabeled as `truck #8`. (UVH-26 separates `SUV`, `MUV`, `Hatchback`, `Sedan`, and `Truck` explicitly.)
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

## 50-Frame Comparison: COCO `YOLOv8s` vs. IISc `UVH-26-MV-YOLOv11-S`

To test how India-specific vehicle detectors behave on this street-level clip (without claiming ground-truth mAP), we ran IISc&rsquo;s released **[`UVH-26-MV-YOLOv11-S.pt`](https://huggingface.co/iisc-aim/UVH-26)** (`Apache-2.0`, 14 fine-grained Indian vehicle classes, trained on Bengaluru *Safe City* CCTV frames, no `person` class) side-by-side with COCO-pretrained `yolov8s.pt` (vehicles only) on 50 evenly sampled frames (`conf=0.30`):

| Metric | COCO `yolov8s.pt` (vehicles only) | IISc `UVH-26-MV-YOLOv11-S` |
|---|---:|---:|
| Total vehicle detections (50 frames) | `353` | `287` |
| Mean confidence | `0.717` | `0.576` |
| Low-confidence detections (`< 0.45`) | `16.7%` | `29.3%` |
| Fine-grained car/SUV/bus classes | `car` only (`214`) | `Sedan: 55`, `SUV: 45`, `Hatchback: 23`, `LCV: 10`, `MUV: 3`, `tempo-traveller: 1` |
| Cross-model group agreement (`IoU ≥ 0.5`) | — | **`90.4%`** (`169 / 187` matched pairs) |

**Takeaway:** On this street-level clip, `UVH-26` gave finer labels in some cases (e.g., Frame `#17`: Suzuki Jimny → **`SUV 0.87`**, vs. COCO&rsquo;s **`truck 0.75`**; Frame `#381`: Creta → **`SUV 0.77`**, white sedan → **`Sedan 0.68`**), **but** also labelled the main blue bus as **`Truck 0.87`** in Frame `#17` and produced oversized or duplicate bus boxes (so `bus: 92` vs. `85` does **not** mean better bus detection). It reported `126` four-wheelers vs. COCO&rsquo;s `214`, and neither model detected a three-wheeler. Without ground-truth labels, we cannot say which model is more accurate; viewpoint shift from elevated CCTV training data is a likely but untested cause. *(Note: confidence scores from two different models are not directly comparable, so `0.576` vs. `0.717` alone does not prove domain shift, and `90.4%` covers only the `187` matched pairs as cross-model agreement, not correctness.)*

![COCO vs UVH-26 Chart](outputs/uvh26_vs_coco_chart.png)
![COCO vs UVH-26 Grid](outputs/uvh26_vs_coco_grid.png)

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

# Optional: reproduce the 50-frame UVH-26 vs. COCO comparison
curl -L -o UVH-26-MV-YOLOv11-S.pt "https://huggingface.co/iisc-aim/UVH-26/resolve/main/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt"
python src/compare_uvh26_vs_coco.py --video data/sample_indian_traffic.mp4 --num-frames 50 --conf 0.30 --out-dir outputs
cp outputs/uvh26_vs_coco_* web/assets/
```

## Honest Limitations & Next Steps

- **No calibrated ego-vehicle dashcam dataset yet:** Evaluating on a fixed, calibrated dashcam clip (e.g., Indian Driving Dataset / IDD) with ego-speed logs would allow TTC to be validated; metric TTC also needs range or calibrated depth.
- **Hand-labelled evaluation and fine-tuning still to do:** Evaluating COCO and `UVH-26` models against manually annotated bounding boxes on calibrated dashcam video (and fine-tuning on Indian-road classes) remains open work.
