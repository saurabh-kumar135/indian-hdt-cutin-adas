from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Tuple


ROAD_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


@dataclass(frozen=True)
class Detection:
    track_id: int
    class_id: int
    class_name: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def bottom_center(self) -> Tuple[float, float]:
        return (self.cx, self.y2)


@dataclass
class RiskConfig:
    # Naive proximity zone (normalized coordinates)
    naive_x_min: float = 0.22
    naive_x_max: float = 0.78
    naive_y_min: float = 0.48
    naive_min_height_ratio: float = 0.12

    # Ego braking corridor trapezoid (narrow at horizon, wide near bumper)
    corridor_top_y: float = 0.52
    corridor_top_half_w: float = 0.10
    corridor_bot_y: float = 1.00
    corridor_bot_half_w: float = 0.30

    # HDT-aware TTC-proxy & cut-in parameters
    history_len: int = 8
    min_close_height_ratio: float = 0.13
    growth_rate_caution: float = 0.08
    lateral_entry_min_h: float = 0.10
    lateral_speed_thresh: float = 0.08 # normalized frame width / sec toward center
    ttc_high_sec: float = 3.0          # HIGH closing: growth_rate >= 1 / ttc_high_sec
    min_fit_points: int = 3            # samples needed before trusting a growth fit
    max_track_gap: int = 3             # reset track state after a longer gap (frames)
    min_persist_frames: int = 3
    cooldown_frames: int = 12


@dataclass
class TrackRiskState:
    history: Deque[Tuple[int, float, float, float, bool]] = field(
        default_factory=lambda: deque(maxlen=8)
    )
    high_streak: int = 0
    alert_active: bool = False
    last_alert_frame: int = -10_000
    last_seen_frame: int = -10_000
    last_reason: str = "none"
    cutin_frame: int = -10_000


def point_in_corridor(
    x_norm: float,
    y_norm: float,
    cfg: RiskConfig,
) -> bool:
    """Return True if normalized ground-contact point (x, y) lies inside ego trapezoid."""
    if y_norm < cfg.corridor_top_y or y_norm > cfg.corridor_bot_y:
        return False
    span = max(cfg.corridor_bot_y - cfg.corridor_top_y, 1e-6)
    alpha = (y_norm - cfg.corridor_top_y) / span
    half_w = cfg.corridor_top_half_w + alpha * (
        cfg.corridor_bot_half_w - cfg.corridor_top_half_w
    )
    return abs(x_norm - 0.5) <= half_w


def corridor_polygon_px(frame_w: int, frame_h: int, cfg: RiskConfig) -> List[Tuple[int, int]]:
    top_y = int(cfg.corridor_top_y * frame_h)
    bot_y = int(cfg.corridor_bot_y * frame_h)
    return [
        (int((0.5 - cfg.corridor_top_half_w) * frame_w), top_y),
        (int((0.5 + cfg.corridor_top_half_w) * frame_w), top_y),
        (int((0.5 + cfg.corridor_bot_half_w) * frame_w), bot_y),
        (int((0.5 - cfg.corridor_bot_half_w) * frame_w), bot_y),
    ]


def evaluate_naive_proximity(
    det: Detection,
    frame_w: int,
    frame_h: int,
    cfg: RiskConfig,
) -> bool:
    """Baseline: alerts whenever any road object sits close inside a broad lower box."""
    x_norm = det.cx / max(frame_w, 1)
    y_norm = det.y2 / max(frame_h, 1)
    h_ratio = det.height / max(frame_h, 1)
    return (
        cfg.naive_x_min <= x_norm <= cfg.naive_x_max
        and y_norm >= cfg.naive_y_min
        and h_ratio >= cfg.naive_min_height_ratio
    )


def _get_state(states: Dict[int, TrackRiskState], track_id: int, frame_idx: int, cfg: RiskConfig) -> TrackRiskState:
    """Fetch per-track state, resetting stale evidence after a tracking gap (cooldown is kept)."""
    st = states.get(track_id)
    if st is None:
        st = states[track_id] = TrackRiskState(history=deque(maxlen=cfg.history_len))
    elif frame_idx - st.last_seen_frame > cfg.max_track_gap:
        st.history.clear()
        st.high_streak = 0
        st.alert_active = False
        st.last_reason = "none"
        st.cutin_frame = -10_000
    st.last_seen_frame = frame_idx
    return st


def _step_persistence(st: TrackRiskState, raw_high: bool, cfg: RiskConfig) -> None:
    """Shared persistence / hysteresis state machine (streak capped)."""
    if raw_high:
        st.high_streak = min(st.high_streak + 1, cfg.min_persist_frames + 1)
    else:
        st.high_streak = max(0, st.high_streak - 1)

    if st.high_streak >= cfg.min_persist_frames:
        st.alert_active = True
    elif st.high_streak == 0:
        st.alert_active = False


def fit_growth_rate(samples: List[Tuple[float, float]]) -> float:
    """Least-squares slope of ln(bbox height) against time (s): relative growth per second."""
    n = len(samples)
    t_mean = sum(t for t, _ in samples) / n
    y = [math.log(h) for _, h in samples]
    y_mean = sum(y) / n
    den = sum((t - t_mean) ** 2 for t, _ in samples)
    if den <= 0:
        return 0.0
    return sum((t - t_mean) * (v - y_mean) for (t, _), v in zip(samples, y)) / den


class CorridorOnlyEvaluator:
    """Ablation baseline: same trapezoid and persistence, no TTC or cut-in check.

    Uses the loosest height floor of the kinematic filter (lateral_entry_min_h),
    so the kinematic filter's raw triggers are a subset of this baseline's.
    """

    def __init__(self, cfg: RiskConfig | None = None) -> None:
        self.cfg = cfg or RiskConfig()
        self.states: Dict[int, TrackRiskState] = {}

    def update(self, det: Detection, frame_idx: int, frame_w: int, frame_h: int) -> bool:
        st = _get_state(self.states, det.track_id, frame_idx, self.cfg)
        in_corridor = point_in_corridor(
            det.cx / max(frame_w, 1), det.y2 / max(frame_h, 1), self.cfg
        )
        raw = in_corridor and det.height / max(frame_h, 1) >= self.cfg.lateral_entry_min_h
        _step_persistence(st, raw, self.cfg)
        return st.alert_active


class HDTCutInEvaluator:
    """HDT-aware cut-in & closing-rate risk filter with persistence and cooldown."""

    def __init__(self, cfg: RiskConfig | None = None) -> None:
        self.cfg = cfg or RiskConfig()
        self.states: Dict[int, TrackRiskState] = {}

    def update(
        self,
        det: Detection,
        frame_idx: int,
        fps: float,
        frame_w: int,
        frame_h: int,
    ) -> dict:
        fps = max(fps, 1.0)
        x_norm = det.cx / max(frame_w, 1)
        y_norm = det.y2 / max(frame_h, 1)
        h_ratio = det.height / max(frame_h, 1)
        in_corridor = point_in_corridor(x_norm, y_norm, self.cfg)

        st = _get_state(self.states, det.track_id, frame_idx, self.cfg)

        growth_rate = 0.0
        ttc_proxy = float("inf")
        lateral_inward_speed = 0.0
        entered_corridor = False
        crossed_center = False
        max_h_jump = 0.0

        if st.history:
            ref_frame, ref_x, _, _, _ = st.history[0]
            prev_in = st.history[-1][4]
            entered_corridor = (not prev_in) and in_corridor
            dt = (frame_idx - ref_frame) / fps
            if dt > 1e-4:
                crossed_center = (ref_x - 0.5) * (x_norm - 0.5) < 0
                if crossed_center:
                    lateral_inward_speed = abs(x_norm - ref_x) / dt
                else:
                    lateral_inward_speed = (abs(ref_x - 0.5) - abs(x_norm - 0.5)) / dt

        st.history.append((frame_idx, x_norm, y_norm, h_ratio, in_corridor))

        samples = [(f / fps, h) for f, _, _, h, _ in st.history if h > 1e-4]
        if len(samples) >= self.cfg.min_fit_points:
            growth_rate = fit_growth_rate(samples)
            if growth_rate > 0.01:
                ttc_proxy = 1.0 / growth_rate
        heights = [h for _, _, _, h, _ in st.history]
        for a, b in zip(heights, heights[1:]):
            if a > 1e-4:
                max_h_jump = max(max_h_jump, (b - a) / a)

        # A cut-in (corridor entry or centreline crossing) is a one-frame event;
        # remember it for history_len frames so persistence can confirm it.
        if (entered_corridor or (crossed_center and in_corridor)) and (
            lateral_inward_speed >= self.cfg.lateral_speed_thresh
        ):
            st.cutin_frame = frame_idx
        recent_cutin = in_corridor and frame_idx - st.cutin_frame < self.cfg.history_len

        # HDT-aware logic: distinguish real closing/cut-in from steady close traffic
        is_closing_fast = (
            in_corridor
            and h_ratio >= self.cfg.min_close_height_ratio
            and growth_rate >= 1.0 / self.cfg.ttc_high_sec
        )
        is_lateral_cutin = (
            h_ratio >= self.cfg.lateral_entry_min_h
            and (
                recent_cutin
                or (
                    in_corridor
                    and lateral_inward_speed >= self.cfg.lateral_speed_thresh * 1.4
                    and growth_rate >= self.cfg.growth_rate_caution
                )
            )
        )

        was_active = st.alert_active
        _step_persistence(st, is_closing_fast or is_lateral_cutin, self.cfg)

        new_alert_event = False
        if st.alert_active and (frame_idx - st.last_alert_frame) >= self.cfg.cooldown_frames:
            st.last_alert_frame = frame_idx
            new_alert_event = True

        if st.alert_active:
            severity = "HIGH"
        elif in_corridor and h_ratio >= self.cfg.min_close_height_ratio and growth_rate >= self.cfg.growth_rate_caution:
            severity = "CAUTION"
        else:
            severity = "SAFE"

        reason = "none"
        if is_closing_fast and is_lateral_cutin:
            reason = "closing_and_cutin"
        elif is_closing_fast:
            reason = "closing_fast"
        elif is_lateral_cutin:
            reason = "lateral_cutin"

        if reason != "none":
            st.last_reason = reason
        elif severity == "HIGH":
            reason = st.last_reason  # hysteresis decay keeps the triggering reason
        elif severity == "CAUTION":
            reason = "approaching"

        return {
            "severity": severity,
            "hdt_alert_active": st.alert_active,
            "hdt_new_event": new_alert_event,
            "high_onset": st.alert_active and not was_active,
            "max_h_jump": round(max_h_jump, 4),
            "in_corridor": in_corridor,
            "entered_corridor": entered_corridor,
            "h_ratio": round(h_ratio, 4),
            "growth_rate": round(growth_rate, 4),
            "ttc_proxy_sec": None if ttc_proxy == float("inf") else round(ttc_proxy, 2),
            "lateral_inward_speed": round(lateral_inward_speed, 4),
            "reason": reason,
        }
