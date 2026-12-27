from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import List

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from ultralytics import YOLO

from risk_logic import (
    ROAD_CLASSES,
    CorridorOnlyEvaluator,
    Detection,
    HDTCutInEvaluator,
    RiskConfig,
    corridor_polygon_px,
    evaluate_naive_proximity,
)


COLOR_SAFE = (80, 200, 120)
COLOR_CAUTION = (0, 200, 255)
COLOR_HIGH = (40, 40, 240)
COLOR_NAIVE = (0, 140, 255)

REPO_ROOT = Path(__file__).resolve().parents[1]
LOW_CONF = 0.45
SHORT_TRACK_FRAMES = 5
SPIKE_JUMP = 0.35
METHODS = [
    ("naive", "Naive Proximity", "#f97316"),
    ("corridor_only", "Corridor-Only", "#7c3aed"),
    ("corridor_kinematics", "Corridor + Kinematics", "#dc2626"),
]


class EpisodeCounter:
    """Frame-level rising-edge alert episodes with cooldown; identical for every method."""

    def __init__(self, cooldown_frames: int) -> None:
        self.cooldown = cooldown_frames
        self.prev_on = False
        self.last_event = -10_000
        self.events = 0

    def step(self, on: bool, frame_idx: int) -> None:
        if on and not self.prev_on and frame_idx - self.last_event >= self.cooldown:
            self.events += 1
            self.last_event = frame_idx
        self.prev_on = on


def draw_panel_overlay(
    frame: np.ndarray,
    title: str,
    subtitle: str,
    alert_on: bool,
    alert_text: str,
    zone_pts: List[tuple] | None = None,
    zone_rect: tuple | None = None,
) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]

    if zone_rect is not None:
        x1, y1, x2, y2 = zone_rect
        overlay = out.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), COLOR_NAIVE, 2)
        cv2.addWeighted(overlay, 0.85, out, 0.15, 0, out)

    if zone_pts is not None:
        pts = np.array(zone_pts, dtype=np.int32).reshape((-1, 1, 2))
        overlay = out.copy()
        cv2.fillPoly(overlay, [pts], (0, 180, 120) if not alert_on else (0, 0, 180))
        cv2.addWeighted(overlay, 0.14, out, 0.86, 0, out)
        cv2.polylines(out, [pts], True, (0, 220, 140) if not alert_on else COLOR_HIGH, 2)

    # Top banner
    cv2.rectangle(out, (0, 0), (w, 56), (18, 22, 30), -1)
    cv2.putText(out, title, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, subtitle, (14, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200, 210, 220), 1, cv2.LINE_AA)

    if alert_on:
        box_w = max(220, 14 + int(len(alert_text) * 10.5))
        box_w = min(box_w, w - 280)
        cv2.rectangle(out, (w - box_w - 12, 10), (w - 12, 46), COLOR_HIGH, -1)
        cv2.putText(out, alert_text, (w - box_w, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)
    else:
        cv2.rectangle(out, (w - 130, 10), (w - 12, 46), (40, 120, 60), -1)
        cv2.putText(out, "CLEAR", (w - 102, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)

    return out


def make_alerts_chart(
    times: List[float], flags: dict, methods: dict, out_path: Path
) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 7), gridspec_kw={"height_ratios": [1.6, 1.4]})
    for lane, (key, label, color) in enumerate(reversed(METHODS)):
        ax1.fill_between(times, lane, [lane + 0.8 * v for v in flags[key]], step="post", color=color)
    ax1.set_yticks([0.4, 1.4, 2.4])
    ax1.set_yticklabels([m[1] for m in reversed(METHODS)])
    ax1.set_ylim(-0.1, 3.0)
    ax1.set_xlabel("Time (seconds)")
    ax1.set_title("Alert-active frames: 3-way ablation", fontweight="bold")

    vals = [methods[k]["active_frames_pct"] for k, _, _ in METHODS]
    bars = ax2.bar([m[1] for m in METHODS], vals, color=[m[2] for m in METHODS], width=0.5)
    for bar, (key, _, _) in zip(bars, METHODS):
        m = methods[key]
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            f"{m['active_frames_pct']}% of frames\n{m['obj_alert_frames']} object-frames\n{m['events']} episodes",
            ha="center", va="bottom", fontsize=9,
        )
    ax2.set_ylim(0, 138)
    ax2.set_ylabel("Active alert frames (%)")
    ax2.set_title("Alert burden only: no ground-truth labels, so this is not accuracy", fontsize=10.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def make_failure_modes_grid(snapshots: List[tuple[str, np.ndarray]], out_path: Path) -> None:
    if not snapshots:
        return
    cols = 2
    rows = 2
    fig, axes = plt.subplots(rows, cols, figsize=(13, 7.6))
    fig.suptitle("Key Snapshots & Honest Failure Modes (Indian HDT Traffic)", fontsize=14, fontweight="bold")
    for idx, ax in enumerate(axes.flat):
        ax.axis("off")
        if idx < len(snapshots):
            caption, img = snapshots[idx]
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.set_title(caption, fontsize=10, fontweight="bold", pad=6)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="data/sample_indian_traffic.mp4")
    parser.add_argument("--model", default="yolov8s.pt")
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--max-frames", type=int, default=450)
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--sync-web", action="store_true", help="copy outputs (except the MP4) to web/assets/")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {args.video}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    eff_fps = src_fps / max(args.frame_stride, 1)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    panel_w = 640
    panel_h = int(round(panel_w * src_h / max(src_w, 1)))
    if panel_h % 2 == 1:
        panel_h += 1

    cfg = RiskConfig()
    evaluator = HDTCutInEvaluator(cfg)
    corridor_eval = CorridorOnlyEvaluator(cfg)
    model = YOLO(args.model)

    video_out = out_dir / "comparison_demo.mp4"
    writer = cv2.VideoWriter(
        str(video_out),
        cv2.VideoWriter_fourcc(*"mp4v"),
        min(eff_fps, 25.0),
        (panel_w * 2, panel_h),
    )

    naive_zone_px = (
        int(cfg.naive_x_min * panel_w),
        int(cfg.naive_y_min * panel_h),
        int(cfg.naive_x_max * panel_w),
        panel_h - 4,
    )
    corridor_px = corridor_polygon_px(panel_w, panel_h, cfg)

    times: List[float] = []
    flags: dict[str, List[int]] = {k: [] for k, _, _ in METHODS}
    counters = {k: EpisodeCounter(cfg.cooldown_frames) for k, _, _ in METHODS}
    obj_frames = {k: 0 for k, _, _ in METHODS}
    csv_rows: List[dict] = []
    track_lengths: dict[int, int] = {}
    total_boxes = low_conf_count = untracked_skipped = 0
    high_onsets = spike_onsets = 0
    gif_frames: List[Image.Image] = []
    class_counts: dict[str, int] = {}

    snap_naive_only: tuple[str, np.ndarray] | None = None
    snap_hdt_high: tuple[str, np.ndarray] | None = None
    snap_crowded: tuple[str, np.ndarray] | None = None
    snap_low_conf: tuple[str, np.ndarray] | None = None
    max_dets_seen = 0

    frame_idx = 0
    raw_idx = 0
    while raw_idx < args.max_frames * args.frame_stride:
        ok, raw_frame = cap.read()
        if not ok:
            break
        raw_idx += 1
        if (raw_idx - 1) % args.frame_stride != 0:
            continue

        frame = cv2.resize(raw_frame, (panel_w, panel_h))
        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=list(ROAD_CLASSES.keys()),
            conf=args.conf,
            verbose=False,
        )

        dets: List[Detection] = []
        r0 = results[0]
        if r0.boxes is not None and len(r0.boxes) > 0:
            xyxy = r0.boxes.xyxy.cpu().numpy()
            confs = r0.boxes.conf.cpu().numpy()
            clss = r0.boxes.cls.cpu().numpy().astype(int)
            ids = (
                r0.boxes.id.cpu().numpy().astype(int)
                if r0.boxes.id is not None
                else [None] * len(xyxy)
            )
            for box, cf, cid, tid in zip(xyxy, confs, clss, ids):
                total_boxes += 1
                low_conf_count += int(cf < LOW_CONF)
                if tid is None:
                    # No ByteTrack ID: never invent one, so no method sees this box
                    untracked_skipped += 1
                    continue
                cname = ROAD_CLASSES.get(int(cid), str(cid))
                dets.append(
                    Detection(
                        track_id=int(tid),
                        class_id=int(cid),
                        class_name=cname,
                        conf=float(cf),
                        x1=float(box[0]),
                        y1=float(box[1]),
                        x2=float(box[2]),
                        y2=float(box[3]),
                    )
                )
                track_lengths[int(tid)] = track_lengths.get(int(tid), 0) + 1
                class_counts[cname] = class_counts.get(cname, 0) + 1

        left = frame.copy()
        right = frame.copy()

        frame_naive_on = False
        frame_hdt_on = False
        frame_corridor_on = False
        frame_hdt_reason = ""
        low_conf_det = None

        for det in dets:
            x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
            n_alert = evaluate_naive_proximity(det, panel_w, panel_h, cfg)
            h_res = evaluator.update(det, frame_idx, eff_fps, panel_w, panel_h)

            c_alert = corridor_eval.update(det, frame_idx, panel_w, panel_h)
            if c_alert:
                frame_corridor_on = True
                obj_frames["corridor_only"] += 1
            if det.conf < LOW_CONF and low_conf_det is None:
                low_conf_det = det
            if h_res["high_onset"]:
                high_onsets += 1
                spike_onsets += int(h_res["max_h_jump"] > SPIKE_JUMP)

            # Left panel (Naive)
            lc = COLOR_HIGH if n_alert else COLOR_SAFE
            cv2.rectangle(left, (x1, y1), (x2, y2), lc, 2)
            cv2.putText(
                left,
                f"{det.class_name} #{det.track_id}",
                (x1, max(y1 - 6, 66)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                lc,
                1,
                cv2.LINE_AA,
            )
            if n_alert:
                frame_naive_on = True
                obj_frames["naive"] += 1

            # Right panel (HDT-aware)
            sev = h_res["severity"]
            rc = COLOR_HIGH if sev == "HIGH" else (COLOR_CAUTION if sev == "CAUTION" else COLOR_SAFE)
            cv2.rectangle(right, (x1, y1), (x2, y2), rc, 2)
            ttc_txt = f" TTC:{h_res['ttc_proxy_sec']}s" if h_res["ttc_proxy_sec"] else ""
            cv2.putText(
                right,
                f"{det.class_name} #{det.track_id}{ttc_txt}",
                (x1, max(y1 - 6, 66)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                rc,
                1,
                cv2.LINE_AA,
            )
            if h_res["hdt_alert_active"]:
                frame_hdt_on = True
                obj_frames["corridor_kinematics"] += 1
                frame_hdt_reason = h_res["reason"]

            if h_res["in_corridor"] or n_alert or c_alert or sev in ("CAUTION", "HIGH"):
                csv_rows.append(
                    {
                        "frame": frame_idx,
                        "time_sec": round(frame_idx / eff_fps, 2),
                        "track_id": det.track_id,
                        "class": det.class_name,
                        "conf": round(det.conf, 3),
                        "naive_alert": int(n_alert),
                        "corridor_only_alert": int(c_alert),
                        "hdt_severity": sev,
                        "hdt_alert_active": int(h_res["hdt_alert_active"]),
                        "hdt_new_event": int(h_res["hdt_new_event"]),
                        "in_corridor": int(h_res["in_corridor"]),
                        "growth_rate_per_s": h_res["growth_rate"],
                        "ttc_proxy_sec": h_res["ttc_proxy_sec"],
                        "lateral_inward_speed": h_res["lateral_inward_speed"],
                        "reason": h_res["reason"],
                    }
                )

        t_sec = frame_idx / eff_fps
        times.append(t_sec)
        for key, on in (
            ("naive", frame_naive_on),
            ("corridor_only", frame_corridor_on),
            ("corridor_kinematics", frame_hdt_on),
        ):
            flags[key].append(int(on))
            counters[key].step(on, frame_idx)

        left_ann = draw_panel_overlay(
            left,
            "Baseline: Naive Proximity Zone",
            f"t={t_sec:5.1f}s | dets={len(dets)} | episodes={counters['naive'].events}",
            frame_naive_on,
            "PROXIMITY ALERT",
            zone_rect=naive_zone_px,
        )
        right_ann = draw_panel_overlay(
            right,
            "Corridor + Kinematics",
            f"t={t_sec:5.1f}s | dets={len(dets)} | episodes={counters['corridor_kinematics'].events}",
            frame_hdt_on,
            f"HIGH ({frame_hdt_reason})" if frame_hdt_reason else "HIGH RISK",
            zone_pts=corridor_px,
        )

        combined = np.hstack([left_ann, right_ann])
        writer.write(combined)
        if t_sec < 6.0 and frame_idx % 2 == 0:
            small = cv2.resize(combined, (720, int(round(panel_h * 720 / (panel_w * 2)))))
            gif_frames.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))

        if frame_naive_on and not frame_hdt_on and snap_naive_only is None and frame_idx >= 15:
            snap_naive_only = (f"t={t_sec:.1f}s: Naive alert ON, Corridor + Kinematics OFF", combined.copy())
        if frame_hdt_on and snap_hdt_high is None:
            snap_hdt_high = (f"t={t_sec:.1f}s: Corridor + Kinematics HIGH ({frame_hdt_reason})", right_ann.copy())
        if len(dets) > max_dets_seen:
            max_dets_seen = len(dets)
            snap_crowded = (f"t={t_sec:.1f}s: Densest frame ({len(dets)} tracked objects)", right_ann.copy())
        if low_conf_det is not None and snap_low_conf is None and frame_idx >= 25:
            d = low_conf_det
            marked = right_ann.copy()
            cv2.rectangle(marked, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), (255, 0, 255), 3)
            snap_low_conf = (
                f"t={t_sec:.1f}s: Low-confidence detection ({d.class_name}, conf {d.conf:.2f}, magenta)",
                marked,
            )

        frame_idx += 1

    cap.release()
    writer.release()

    duration_sec = frame_idx / max(eff_fps, 1.0)
    methods = {}
    for key, label, _ in METHODS:
        active = sum(flags[key])
        methods[key] = {
            "label": label,
            "events": counters[key].events,
            "events_per_min": round(counters[key].events / max(duration_sec / 60.0, 1e-6), 2),
            "active_frames": active,
            "active_frames_pct": round(100.0 * active / max(frame_idx, 1), 1),
            "obj_alert_frames": obj_frames[key],
        }

    def pct(a: int, b: int) -> float:
        return round(100.0 * a / b, 1) if b else 0.0

    short = sum(n < SHORT_TRACK_FRAMES for n in track_lengths.values())
    metrics = {
        "video": args.video,
        "model": args.model,
        "conf_threshold": args.conf,
        "frames_processed": frame_idx,
        "effective_fps": round(eff_fps, 2),
        "duration_sec": round(duration_sec, 2),
        "methods": methods,
        "failure_telemetry": {
            "short_track_pct": pct(short, len(track_lengths)),
            "short_tracks": short,
            "total_tracks": len(track_lengths),
            "bbox_spike_high_pct": pct(spike_onsets, high_onsets),
            "bbox_spike_high_triggers": spike_onsets,
            "high_triggers": high_onsets,
            "low_conf_detection_pct": pct(low_conf_count, total_boxes),
            "low_conf_detections": low_conf_count,
            "total_detections": total_boxes,
            "untracked_boxes_skipped": untracked_skipped,
        },
        "class_detection_counts": class_counts,
        "total_logged_rows": len(csv_rows),
    }

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    csv_path = out_dir / "events_log.csv"
    fieldnames = [
        "frame", "time_sec", "track_id", "class", "conf",
        "naive_alert", "corridor_only_alert", "hdt_severity", "hdt_alert_active", "hdt_new_event",
        "in_corridor", "growth_rate_per_s", "ttc_proxy_sec",
        "lateral_inward_speed", "reason",
    ]
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(csv_rows)

    make_alerts_chart(times, flags, methods, out_dir / "alerts_comparison.png")
    if gif_frames:
        gif_frames[0].save(
            out_dir / "demo_preview.gif", save_all=True, append_images=gif_frames[1:],
            duration=int(round(2000 / eff_fps)), loop=0, optimize=True,
        )

    snaps = [s for s in [snap_naive_only, snap_hdt_high, snap_crowded, snap_low_conf] if s is not None]
    make_failure_modes_grid(snaps, out_dir / "failure_modes_grid.png")

    print("METRICS:", json.dumps(metrics, indent=2))

    if args.sync_web:
        assets = REPO_ROOT / "web" / "assets"
        assets.mkdir(parents=True, exist_ok=True)
        for src in sorted(out_dir.iterdir()):
            if src.is_file() and src.name != "comparison_demo.mp4":
                shutil.copy2(src, assets / src.name)
        print(f"Synced outputs to {assets}")


if __name__ == "__main__":
    main()
