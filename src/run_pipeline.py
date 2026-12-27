from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

from risk_logic import (
    ROAD_CLASSES,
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
    times: List[float],
    naive_flags: List[int],
    hdt_flags: List[int],
    naive_obj_frames: int,
    hdt_obj_frames: int,
    total_frames: int,
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 6.2), gridspec_kw={"height_ratios": [2.1, 1.4]})
    fig.patch.set_facecolor("#ffffff")

    ax1.fill_between(times, naive_flags, step="post", alpha=0.42, color="#f97316", label="Naive Proximity Alert Active")
    ax1.fill_between(times, [x * 0.65 for x in hdt_flags], step="post", alpha=0.82, color="#dc2626", label="HDT-Aware HIGH Alert Active")
    ax1.set_ylim(-0.05, 1.15)
    ax1.set_yticks([0, 1])
    ax1.set_yticklabels(["Clear", "Alert"])
    ax1.set_xlabel("Time (seconds)")
    ax1.set_title("Frame-by-Frame Alert Timeline: Naive Proximity vs. HDT-Aware Cut-In Filter", fontweight="bold")
    ax1.legend(loc="upper right", frameon=True)
    ax1.grid(axis="x", linestyle="--", alpha=0.4)

    naive_pct = 100.0 * sum(naive_flags) / max(total_frames, 1)
    hdt_pct = 100.0 * sum(hdt_flags) / max(total_frames, 1)
    pct_reduction = 100.0 * (sum(naive_flags) - sum(hdt_flags)) / max(sum(naive_flags), 1)
    obj_reduction = 100.0 * (naive_obj_frames - hdt_obj_frames) / max(naive_obj_frames, 1)

    labels = ["Naive Proximity\n(Baseline)", "HDT-Aware Filter\n(TTC-proxy + Corridor)"]
    vals = [naive_pct, hdt_pct]
    bars = ax2.bar(labels, vals, color=["#f97316", "#2563eb"], width=0.46)
    ax2.set_ylabel("Active Alert Frames (%)")
    ax2.set_title(
        f"Apples-to-Apples Alert Burden  |  Frame Reduction: {pct_reduction:.1f}%  |  Alerting Object-Frames: {naive_obj_frames} -> {hdt_obj_frames} ({obj_reduction:.1f}% reduction)",
        fontweight="bold",
        fontsize=10.5,
    )
    for bar, pct, fr, ob in zip(bars, vals, [sum(naive_flags), sum(hdt_flags)], [naive_obj_frames, hdt_obj_frames]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2.5,
            f"{pct:.1f}% ({fr}/{total_frames} frames)\n{ob} obj-alert frames",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax2.set_ylim(0, 128)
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
    naive_flags: List[int] = []
    hdt_flags: List[int] = []
    csv_rows: List[dict] = []

    naive_events = 0
    hdt_events = 0
    naive_obj_frames = 0
    hdt_obj_frames = 0
    prev_naive_on = False
    prev_hdt_on = False
    last_naive_event_frame = -10_000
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
                else np.arange(len(xyxy))
            )
            for box, cf, cid, tid in zip(xyxy, confs, clss, ids):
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
                class_counts[cname] = class_counts.get(cname, 0) + 1

        left = frame.copy()
        right = frame.copy()

        frame_naive_on = False
        frame_hdt_on = False
        frame_hdt_reason = ""
        low_conf_box = False

        for det in dets:
            x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
            n_alert = evaluate_naive_proximity(det, panel_w, panel_h, cfg)
            h_res = evaluator.update(det, frame_idx, eff_fps, panel_w, panel_h)

            if det.conf < 0.42:
                low_conf_box = True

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
                naive_obj_frames += 1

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
                hdt_obj_frames += 1
                frame_hdt_reason = h_res["reason"]
            if h_res["hdt_new_event"]:
                hdt_events += 1

            if n_alert or sev in ("CAUTION", "HIGH"):
                csv_rows.append(
                    {
                        "frame": frame_idx,
                        "time_sec": round(frame_idx / eff_fps, 2),
                        "track_id": det.track_id,
                        "class": det.class_name,
                        "conf": round(det.conf, 3),
                        "naive_alert": int(n_alert),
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

        if frame_naive_on and (not prev_naive_on or (frame_idx - last_naive_event_frame) >= cfg.cooldown_frames):
            if not prev_naive_on:
                naive_events += 1
                last_naive_event_frame = frame_idx
        prev_naive_on = frame_naive_on

        t_sec = frame_idx / eff_fps
        times.append(t_sec)
        naive_flags.append(int(frame_naive_on))
        hdt_flags.append(int(frame_hdt_on))

        left_ann = draw_panel_overlay(
            left,
            "Baseline: Naive Proximity Zone",
            f"t={t_sec:5.1f}s | dets={len(dets)} | events={naive_events}",
            frame_naive_on,
            "PROXIMITY ALERT",
            zone_rect=naive_zone_px,
        )
        right_ann = draw_panel_overlay(
            right,
            "HDT-Aware: TTC-Proxy + Corridor",
            f"t={t_sec:5.1f}s | dets={len(dets)} | events={hdt_events}",
            frame_hdt_on,
            f"HIGH ({frame_hdt_reason})" if frame_hdt_reason else "HIGH RISK",
            zone_pts=corridor_px,
        )

        combined = np.hstack([left_ann, right_ann])
        writer.write(combined)

        if frame_naive_on and not frame_hdt_on and snap_naive_only is None and frame_idx >= 15:
            snap_naive_only = (f"t={t_sec:.1f}s: Naive FALSE-ALARM Suppressed by HDT Filter", combined.copy())
        if frame_hdt_on and snap_hdt_high is None:
            snap_hdt_high = (f"t={t_sec:.1f}s: HDT-Aware HIGH Alert ({frame_hdt_reason})", right_ann.copy())
        if len(dets) > max_dets_seen:
            max_dets_seen = len(dets)
            snap_crowded = (f"t={t_sec:.1f}s: Dense HDT Frame ({len(dets)} tracked objects)", right_ann.copy())
        if low_conf_box and snap_low_conf is None and frame_idx >= 25:
            snap_low_conf = (f"t={t_sec:.1f}s: Low-Conf / Missing Indian Class (e.g. auto-rickshaw)", right_ann.copy())

        frame_idx += 1

    cap.release()
    writer.release()

    duration_sec = frame_idx / max(eff_fps, 1.0)
    naive_alert_frames = sum(naive_flags)
    hdt_alert_frames = sum(hdt_flags)
    reduction_pct = (
        100.0 * (naive_alert_frames - hdt_alert_frames) / naive_alert_frames
        if naive_alert_frames > 0
        else 0.0
    )

    metrics = {
        "video": args.video,
        "model": args.model,
        "frames_processed": frame_idx,
        "effective_fps": round(eff_fps, 2),
        "duration_sec": round(duration_sec, 2),
        "naive_alert_events": naive_events,
        "hdt_alert_events": hdt_events,
        "naive_alerts_per_min": round(naive_events / max(duration_sec / 60.0, 1e-6), 2),
        "hdt_alerts_per_min": round(hdt_events / max(duration_sec / 60.0, 1e-6), 2),
        "naive_active_alert_frames": naive_alert_frames,
        "hdt_active_alert_frames": hdt_alert_frames,
        "naive_obj_alert_frames": naive_obj_frames,
        "hdt_obj_alert_frames": hdt_obj_frames,
        "obj_alert_frame_reduction_pct": round(
            100.0 * (naive_obj_frames - hdt_obj_frames) / max(naive_obj_frames, 1), 1
        ),
        "active_alert_frame_reduction_pct": round(reduction_pct, 1),
        "class_detection_counts": class_counts,
        "total_logged_rows": len(csv_rows),
    }

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    csv_path = out_dir / "events_log.csv"
    fieldnames = [
        "frame", "time_sec", "track_id", "class", "conf",
        "naive_alert", "hdt_severity", "hdt_alert_active", "hdt_new_event",
        "in_corridor", "growth_rate_per_s", "ttc_proxy_sec",
        "lateral_inward_speed", "reason",
    ]
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(csv_rows)

    make_alerts_chart(
        times, naive_flags, hdt_flags, naive_obj_frames, hdt_obj_frames,
        frame_idx, out_dir / "alerts_comparison.png",
    )

    snaps = [s for s in [snap_naive_only, snap_hdt_high, snap_crowded, snap_low_conf] if s is not None]
    make_failure_modes_grid(snaps, out_dir / "failure_modes_grid.png")

    print("METRICS:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
