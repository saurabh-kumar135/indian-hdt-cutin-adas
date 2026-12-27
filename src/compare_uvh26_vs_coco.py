"""Head-to-head comparison: COCO YOLOv8s vs. IISc UVH-26-MV-YOLOv11-S on 50 sampled frames.

Honest domain note:
- UVH-26 is trained on Bengaluru Safe City CCTV viewpoints (vehicle-only, 14 fine-grained classes, no 'person').
- COCO YOLOv8s includes 'person' and is trained on general consumer photography (no 'Three-wheeler' class).
- This script reports raw detections, mapped vehicle-group counts, confidence stats, and visual side-by-side
  snapshots WITHOUT claiming ground-truth mAP (no hand-labeled boxes yet).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO


# Standardize both models onto comparable vehicle groups (person tracked separately)
COCO_TO_GROUP = {
    "car": "four_wheeler",
    "bus": "bus",
    "truck": "truck",
    "motorcycle": "two_wheeler",
    "bicycle": "bicycle",
}

UVH_TO_GROUP = {
    "Hatchback": "four_wheeler",
    "Sedan": "four_wheeler",
    "SUV": "four_wheeler",
    "MUV": "four_wheeler",
    "Van": "four_wheeler",
    "Bus": "bus",
    "Mini-bus": "bus",
    "Tempo-traveller": "bus",
    "tempo-traveller": "bus",
    "Truck": "truck",
    "LCV": "truck",
    "Three-wheeler": "three_wheeler",
    "Two-wheeler": "two_wheeler",
    "Bicycle": "bicycle",
    "bicycle": "bicycle",
    "Others": "others",
}

COCO_VEHICLE_IDS = [1, 2, 3, 5, 7]  # bicycle, car, motorcycle, bus, truck
COLOR_COCO = (0, 165, 255)   # orange
COLOR_UVH = (60, 220, 120)   # green
COLOR_3W = (255, 80, 220)    # magenta for Three-wheeler


def iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-6)


def draw_boxes(img: np.ndarray, dets: List[dict], title: str, color_default: tuple) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    cv2.rectangle(out, (0, 0), (w, 36), (16, 20, 28), -1)
    cv2.putText(out, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)
    for d in dets:
        x1, y1, x2, y2 = [int(v) for v in d["xyxy"]]
        c = COLOR_3W if d["label"] == "Three-wheeler" else color_default
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 2)
        txt = f"{d['label']} {d['conf']:.2f}"
        cv2.putText(out, txt, (x1, max(y1 - 5, 48)), cv2.FONT_HERSHEY_SIMPLEX, 0.39, c, 1, cv2.LINE_AA)
    return out


def make_chart(summary: dict, out_path: Path) -> None:
    groups = ["four_wheeler", "bus", "two_wheeler", "three_wheeler", "truck", "bicycle"]
    labels = ["4-Wheeler\n(Car/SUV/Hatch)", "Bus /\nMini-bus", "Two-\nwheeler", "Three-\nwheeler", "Truck /\nLCV", "Bicycle"]
    coco_vals = [summary["coco"]["group_counts"].get(g, 0) for g in groups]
    uvh_vals = [summary["uvh26"]["group_counts"].get(g, 0) for g in groups]

    x = np.arange(len(groups))
    w = 0.37
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [2.0, 1.15]})
    fig.patch.set_facecolor("#ffffff")

    b1 = ax1.bar(x - w / 2, coco_vals, w, color="#f97316", label="COCO YOLOv8s (vehicles only)")
    b2 = ax1.bar(x + w / 2, uvh_vals, w, color="#16a34a", label="IISc UVH-26-MV-YOLOv11-S")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylabel("Detections across 50 sampled frames")
    ax1.set_title("Vehicle Group Counts: COCO vs. UVH-26 (No Ground-Truth mAP Yet)", fontweight="bold", fontsize=10.5)
    ax1.legend(loc="upper right")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        if h > 0:
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{int(h)}", ha="center", va="bottom", fontsize=7.8)

    # Right panel: confidence comparison
    ax2.bar(
        ["COCO\nYOLOv8s", "UVH-26\nYOLOv11-S"],
        [summary["coco"]["mean_conf"], summary["uvh26"]["mean_conf"]],
        color=["#f97316", "#16a34a"],
        width=0.5,
    )
    ax2.set_ylim(0, 1.0)
    ax2.set_ylabel("Mean Detection Confidence")
    ax2.set_title("Mean Confidence (50 Frames)", fontweight="bold", fontsize=10.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for i, (m, lc) in enumerate([
        (summary["coco"]["mean_conf"], summary["coco"]["low_conf_pct"]),
        (summary["uvh26"]["mean_conf"], summary["uvh26"]["low_conf_pct"]),
    ]):
        ax2.text(i, m + 0.03, f"{m:.2f}\n({lc:.1f}% <0.45)", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="data/sample_indian_traffic.mp4")
    parser.add_argument("--coco-model", default="yolov8s.pt")
    parser.add_argument("--uvh-model", default="UVH-26-MV-YOLOv11-S.pt")
    parser.add_argument("--num-frames", type=int, default=50)
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    indices = np.linspace(0, max(total_frames - 1, 0), args.num_frames, dtype=int).tolist()

    coco = YOLO(args.coco_model)
    uvh = YOLO(args.uvh_model)

    print("UVH-26 model names:", uvh.names)

    coco_raw: Counter[str] = Counter()
    coco_group: Counter[str] = Counter()
    coco_confs: List[float] = []

    uvh_raw: Counter[str] = Counter()
    uvh_group: Counter[str] = Counter()
    uvh_confs: List[float] = []

    matched_pairs = 0
    matched_same_group = 0
    uvh_only_3w_frames = 0
    snapshots: List[Tuple[str, np.ndarray]] = []
    target_snap_indices = {indices[2], indices[16], indices[30], indices[44]}

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        frame_rs = cv2.resize(frame, (640, 360))

        rc = coco.predict(frame_rs, conf=args.conf, classes=COCO_VEHICLE_IDS, verbose=False)[0]
        c_dets: List[dict] = []
        if rc.boxes is not None:
            for box, cf, cid in zip(rc.boxes.xyxy.cpu().numpy(), rc.boxes.conf.cpu().numpy(), rc.boxes.cls.cpu().numpy().astype(int)):
                lbl = coco.names[int(cid)]
                grp = COCO_TO_GROUP.get(lbl, "other")
                coco_raw[lbl] += 1
                coco_group[grp] += 1
                coco_confs.append(float(cf))
                c_dets.append({"xyxy": box.tolist(), "conf": float(cf), "label": lbl, "group": grp})

        ru = uvh.predict(frame_rs, conf=args.conf, verbose=False)[0]
        u_dets: List[dict] = []
        has_3w = False
        if ru.boxes is not None:
            for box, cf, cid in zip(ru.boxes.xyxy.cpu().numpy(), ru.boxes.conf.cpu().numpy(), ru.boxes.cls.cpu().numpy().astype(int)):
                lbl = uvh.names[int(cid)]
                grp = UVH_TO_GROUP.get(lbl, "others")
                uvh_raw[lbl] += 1
                uvh_group[grp] += 1
                uvh_confs.append(float(cf))
                if lbl == "Three-wheeler":
                    has_3w = True
                u_dets.append({"xyxy": box.tolist(), "conf": float(cf), "label": lbl, "group": grp})

        if has_3w:
            uvh_only_3w_frames += 1

        # Greedy IoU >= 0.5 matching between the two models (vehicles only)
        used = set()
        for cd in c_dets:
            best_i, best_iou = -1, 0.5
            for j, ud in enumerate(u_dets):
                if j in used:
                    continue
                val = iou(tuple(cd["xyxy"]), tuple(ud["xyxy"]))
                if val >= best_iou:
                    best_iou, best_i = val, j
            if best_i >= 0:
                used.add(best_i)
                matched_pairs += 1
                if cd["group"] == u_dets[best_i]["group"]:
                    matched_same_group += 1

        if idx in target_snap_indices and len(snapshots) < 4:
            left = draw_boxes(frame_rs, c_dets, f"COCO YOLOv8s (t={idx/fps:.1f}s, {len(c_dets)} veh)", COLOR_COCO)
            right = draw_boxes(frame_rs, u_dets, f"UVH-26 YOLOv11-S (t={idx/fps:.1f}s, {len(u_dets)} veh)", COLOR_UVH)
            snapshots.append((f"Frame #{idx} (t={idx/fps:.1f}s): COCO vs. UVH-26", np.hstack([left, right])))

    cap.release()

    summary = {
        "video": args.video,
        "frames_sampled": len(indices),
        "conf_threshold": args.conf,
        "note": "Vehicle-only comparison across 50 evenly sampled frames. No ground-truth mAP claimed; UVH-26 is trained on Bengaluru CCTV (no 'person' class).",
        "coco": {
            "model": args.coco_model,
            "total_vehicle_dets": sum(coco_raw.values()),
            "raw_counts": dict(coco_raw.most_common()),
            "group_counts": dict(coco_group.most_common()),
            "mean_conf": round(float(np.mean(coco_confs)) if coco_confs else 0.0, 3),
            "low_conf_pct": round(100.0 * sum(c < 0.45 for c in coco_confs) / max(len(coco_confs), 1), 1),
        },
        "uvh26": {
            "model": args.uvh_model,
            "source": "https://huggingface.co/iisc-aim/UVH-26",
            "total_vehicle_dets": sum(uvh_raw.values()),
            "raw_counts": dict(uvh_raw.most_common()),
            "group_counts": dict(uvh_group.most_common()),
            "mean_conf": round(float(np.mean(uvh_confs)) if uvh_confs else 0.0, 3),
            "low_conf_pct": round(100.0 * sum(c < 0.45 for c in uvh_confs) / max(len(uvh_confs), 1), 1),
            "frames_with_three_wheeler": uvh_only_3w_frames,
        },
        "cross_model_iou_0_5": {
            "matched_vehicle_pairs": matched_pairs,
            "same_group_agreement": matched_same_group,
            "group_agreement_pct": round(100.0 * matched_same_group / max(matched_pairs, 1), 1),
        },
    }

    (out_dir / "uvh26_vs_coco_metrics.json").write_text(json.dumps(summary, indent=2))
    make_chart(summary, out_dir / "uvh26_vs_coco_chart.png")

    if snapshots:
        fig, axes = plt.subplots(len(snapshots), 1, figsize=(12.2, 3.65 * len(snapshots)))
        if len(snapshots) == 1:
            axes = [axes]
        fig.suptitle("Side-by-Side Vehicle Detection: COCO YOLOv8s (Left) vs. IISc UVH-26-MV-YOLOv11-S (Right)", fontweight="bold", fontsize=13)
        for ax, (cap_txt, img) in zip(axes, snapshots):
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.set_title(cap_txt, fontsize=10, fontweight="bold", pad=4)
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(out_dir / "uvh26_vs_coco_grid.png", dpi=140)
        plt.close(fig)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
