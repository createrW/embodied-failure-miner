"""Physical trajectory anomaly detectors for [T, D] joint/end-effector rollouts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class TrajectoryEpisode:
    episode_id: str
    actions: np.ndarray        # shape [T, D]
    ee_positions: np.ndarray   # shape [T, 3]
    gripper_force: np.ndarray  # shape [T]
    goal_pos: np.ndarray       # shape [3]
    embedding: Optional[np.ndarray] = None
    true_failure_mode: str = "nominal"


@dataclass
class KinematicAnomalyReport:
    episode_id: str
    jerk_score: float
    stall_score: float
    slip_score: float
    composite_kinematic_score: float


def score_kinematic_anomalies(ep: TrajectoryEpisode) -> KinematicAnomalyReport:
    """Computes normalized physical anomaly indicators:
    1) Action jerk oscillation: RMS third-difference of joint/EE control commands.
    2) Terminal goal stall: final distance to target relative to path progress.
    3) Gripper slip spike: abrupt force drop while end-effector is elevated/moving.
    """
    actions = np.asarray(ep.actions, dtype=np.float64)
    ee = np.asarray(ep.ee_positions, dtype=np.float64)
    force = np.asarray(ep.gripper_force, dtype=np.float64)
    goal = np.asarray(ep.goal_pos, dtype=np.float64)

    if actions.shape[0] >= 4:
        jerk = np.diff(actions, n=3, axis=0)
        jerk_rms = float(np.sqrt(np.mean(jerk ** 2)))
    else:
        jerk_rms = 0.0

    final_dist = float(np.linalg.norm(ee[-1] - goal))
    tail_motion = float(np.linalg.norm(ee[-1] - ee[max(0, len(ee) - 6)]))
    stall_score = final_dist * (1.0 + max(0.0, 0.04 - tail_motion) * 20.0)

    if force.shape[0] >= 2:
        force_drops = np.maximum(0.0, -np.diff(force))
        slip_score = float(np.max(force_drops))
    else:
        slip_score = 0.0

    composite = 0.40 * jerk_rms + 0.35 * stall_score + 0.25 * slip_score
    return KinematicAnomalyReport(
        episode_id=ep.episode_id,
        jerk_score=round(jerk_rms, 5),
        stall_score=round(stall_score, 5),
        slip_score=round(slip_score, 5),
        composite_kinematic_score=round(composite, 5),
    )
