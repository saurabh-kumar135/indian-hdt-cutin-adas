import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from risk_logic import (
    Detection,
    HDTCutInEvaluator,
    RiskConfig,
    evaluate_naive_proximity,
    point_in_corridor,
)


def make_det(tid: int, cx: float, y2: float, h: float, w: float = 80.0) -> Detection:
    return Detection(
        track_id=tid,
        class_id=2,
        class_name="car",
        conf=0.85,
        x1=cx - w / 2,
        y1=y2 - h,
        x2=cx + w / 2,
        y2=y2,
    )


def test_corridor_geometry():
    cfg = RiskConfig()
    # Center near bottom bumper is inside
    assert point_in_corridor(0.50, 0.90, cfg) is True
    # Far side of road is outside
    assert point_in_corridor(0.10, 0.80, cfg) is False
    # Above horizon is outside
    assert point_in_corridor(0.50, 0.30, cfg) is False


def test_steady_close_vehicle_suppressed_by_hdt_filter():
    cfg = RiskConfig(min_persist_frames=3, history_len=6)
    ev = HDTCutInEvaluator(cfg)
    naive_alerts = 0
    hdt_alerts = 0
    for f in range(15):
        # Close car staying at constant distance inside center lane
        det = make_det(tid=1, cx=320, y2=310, h=72)
        if evaluate_naive_proximity(det, 640, 360, cfg):
            naive_alerts += 1
        res = ev.update(det, f, fps=15.0, frame_w=640, frame_h=360)
        if res["hdt_alert_active"]:
            hdt_alerts += 1
    assert naive_alerts == 15
    assert hdt_alerts == 0


def test_fast_closing_vehicle_triggers_hdt_high_with_persistence():
    cfg = RiskConfig(min_persist_frames=3, history_len=6, cooldown_frames=10)
    ev = HDTCutInEvaluator(cfg)
    active_frames = 0
    events = 0
    for f in range(18):
        # Rapidly growing height inside ego corridor
        h = 52 + f * 5.0
        det = make_det(tid=2, cx=320, y2=320, h=h)
        res = ev.update(det, f, fps=15.0, frame_w=640, frame_h=360)
        if res["hdt_alert_active"]:
            active_frames += 1
        if res["hdt_new_event"]:
            events += 1
    assert active_frames >= 3
    assert events >= 1


def test_lateral_cutin_entering_corridor_triggers_alert():
    cfg = RiskConfig(min_persist_frames=3, history_len=6, lateral_speed_thresh=0.06)
    ev = HDTCutInEvaluator(cfg)
    triggered = False
    for f in range(14):
        # Starts outside corridor on left, cuts inward toward center lane
        cx = 160 + f * 15.0
        h = 62 + f * 1.2
        det = make_det(tid=3, cx=cx, y2=315, h=h)
        res = ev.update(det, f, fps=15.0, frame_w=640, frame_h=360)
        if res["hdt_alert_active"]:
            triggered = True
    assert triggered is True
