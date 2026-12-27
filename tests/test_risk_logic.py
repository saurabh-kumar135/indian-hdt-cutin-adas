import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from risk_logic import (
    CorridorOnlyEvaluator,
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


def run(ev, det, f):
    return ev.update(det, f, fps=15.0, frame_w=640, frame_h=360)


def test_lateral_cutin_entering_corridor_triggers_alert():
    cfg = RiskConfig(min_persist_frames=3, history_len=6, lateral_speed_thresh=0.06)
    ev = HDTCutInEvaluator(cfg)
    reasons = []
    for f in range(14):
        # Constant height (no closing): starts outside on the left, cuts inward
        res = run(ev, make_det(tid=3, cx=160 + f * 15.0, y2=315, h=70), f)
        if res["hdt_alert_active"]:
            reasons.append(res["reason"])
    assert reasons
    assert set(reasons) == {"lateral_cutin"}


def test_hysteresis_decay_retains_reason():
    ev = HDTCutInEvaluator(RiskConfig())
    h = 60.0
    for f in range(10):
        h *= 1.05
        run(ev, make_det(tid=4, cx=320, y2=320, h=h), f)
    decayed = 0
    for f in range(10, 30):
        res = run(ev, make_det(tid=4, cx=320, y2=320, h=h), f)
        if res["severity"] == "HIGH":
            decayed += 1
            assert res["reason"] == "closing_fast"
    assert decayed > 0


def test_high_streak_is_capped():
    cfg = RiskConfig(min_persist_frames=3)
    ev = HDTCutInEvaluator(cfg)
    for f in range(20):
        run(ev, make_det(tid=5, cx=320, y2=320, h=60 * 1.05**f), f)
    assert ev.states[5].high_streak == cfg.min_persist_frames + 1


def test_track_gap_resets_state():
    ev = HDTCutInEvaluator(RiskConfig())
    for f in range(10):
        run(ev, make_det(tid=6, cx=320, y2=320, h=60 * 1.05**f), f)
    assert ev.states[6].alert_active
    res = run(ev, make_det(tid=6, cx=320, y2=320, h=100), 12)  # gap == 3: kept
    assert res["hdt_alert_active"]
    res = run(ev, make_det(tid=6, cx=320, y2=320, h=100), 16)  # gap == 4: reset
    assert not res["hdt_alert_active"]
    assert ev.states[6].high_streak == 0
    assert len(ev.states[6].history) == 1


def test_symmetric_centerline_crossing_is_detected():
    ev = HDTCutInEvaluator(RiskConfig())
    run(ev, make_det(tid=7, cx=0.45 * 640, y2=320, h=70), 0)
    reasons = []
    for f in range(1, 6):
        res = run(ev, make_det(tid=7, cx=0.55 * 640, y2=320, h=70), f)
        assert res["lateral_inward_speed"] >= ev.cfg.lateral_speed_thresh
        reasons.append(res["reason"])
    assert "lateral_cutin" in reasons


def test_corridor_only_differs_from_kinematics_on_steady_traffic():
    cfg = RiskConfig()
    corridor = CorridorOnlyEvaluator(cfg)
    kinematic = HDTCutInEvaluator(cfg)
    c_on = k_on = 0
    for f in range(15):
        det = make_det(tid=8, cx=320, y2=310, h=72)
        c_on += corridor.update(det, f, frame_w=640, frame_h=360)
        k_on += run(kinematic, det, f)["hdt_alert_active"]
    assert c_on == 15 - (cfg.min_persist_frames - 1)
    assert k_on == 0
