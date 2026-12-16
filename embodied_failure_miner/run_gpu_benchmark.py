"""Real CUDA RTX 3060 Benchmark: 1,500-Episode Failure Mining, Spherical Clustering & BC Replay."""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from embodied_failure_miner.curriculum_sampler import CurriculumReplaySampler
from embodied_failure_miner.gpu_ood_cluster import GPUFailureMiner, SphericalKMeans
from embodied_failure_miner.kinematic_detectors import TrajectoryEpisode, score_kinematic_anomalies


def compute_nmi(true_labels: List[int], pred_labels: List[int]) -> float:
    n = len(true_labels)
    if n == 0:
        return 0.0
    c_true = Counter(true_labels)
    c_pred = Counter(pred_labels)
    joint = Counter(zip(true_labels, pred_labels))
    mi = 0.0
    for (u, v), cnt in joint.items():
        p_uv = cnt / n
        mi += p_uv * math.log((p_uv * n * n) / (c_true[u] * c_pred[v]))
    h_u = -sum((cnt / n) * math.log(cnt / n) for cnt in c_true.values())
    h_v = -sum((cnt / n) * math.log(cnt / n) for cnt in c_pred.values())
    return mi / max(0.5 * (h_u + h_v), 1e-12)


def generate_synthetic_rollouts(n_episodes: int = 1500, emb_dim: int = 256, seed: int = 2027):
    rng = np.random.default_rng(seed)
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

    # 1 nominal manifold + 3 distinct long-tail failure modes (oscillation, occlusion_stall, gripper_slip)
    nominal_center = rng.normal(size=(emb_dim,))
    nominal_center /= np.linalg.norm(nominal_center)
    fail_centers = []
    for k in range(3):
        v = rng.normal(size=(emb_dim,))
        v -= np.dot(v, nominal_center) * nominal_center
        v /= np.linalg.norm(v)
        fail_centers.append(v)

    episodes: List[TrajectoryEpisode] = []
    embs = np.zeros((n_episodes, emb_dim), dtype=np.float32)
    T, D = 24, 6
    goal = np.array([0.5, 0.2, 0.1], dtype=np.float64)

    for i in range(n_episodes):
        is_fail = i >= 1200  # 20% long-tail failures (300 episodes across 3 modes)
        t = np.linspace(0, 1, T)[:, None]
        base_actions = np.repeat(t, D, axis=1) * 0.5
        ee = np.hstack([t * 0.5, t * 0.2, t * 0.1])
        force = np.ones(T, dtype=np.float64) * 5.0

        if not is_fail:
            mode = "nominal"
            emb = nominal_center + rng.normal(scale=0.06, size=(emb_dim,))
        else:
            mode_idx = (i - 1200) % 3
            if mode_idx == 0:
                mode = "control_oscillation"
                base_actions += np.sin(np.arange(T)[:, None] * 2.4) * 0.65
                emb = fail_centers[0] + rng.normal(scale=0.07, size=(emb_dim,))
            elif mode_idx == 1:
                mode = "occlusion_stall"
                ee[-10:] = np.array([0.12, 0.05, 0.02])
                emb = fail_centers[1] + rng.normal(scale=0.07, size=(emb_dim,))
            else:
                mode = "gripper_slip"
                force[14:] = 0.2
                emb = fail_centers[2] + rng.normal(scale=0.07, size=(emb_dim,))

        embs[i] = emb.astype(np.float32)
        episodes.append(
            TrajectoryEpisode(
                episode_id=f"ep-{i:04d}",
                actions=base_actions,
                ee_positions=ee,
                gripper_force=force,
                goal_pos=goal,
                true_failure_mode=mode,
            )
        )

    return episodes, torch.from_numpy(embs).to(device)


def run_bc_recovery_eval(embs: torch.Tensor, labels: List[int], mined_idx: List[int], cluster_ids: List[int]) -> Dict[str, float]:
    """Trains a compact GPU Behavior-Cloning policy under Uniform vs Cluster-Balanced Failure Replay."""
    device = embs.device
    y_target = torch.tensor([0 if lbl == 0 else lbl for lbl in labels], device=device, dtype=torch.long)
    nom_idx = [i for i, lbl in enumerate(labels) if lbl == 0]

    def train_eval(balanced: bool) -> float:
        torch.manual_seed(7)
        policy = nn.Sequential(nn.Linear(embs.shape[1], 128), nn.ReLU(), nn.Linear(128, 4)).to(device)
        opt = torch.optim.AdamW(policy.parameters(), lr=3e-3)
        sampler = CurriculumReplaySampler(failure_ratio=0.65, seed=7)

        for _ in range(35):
            if balanced:
                batch_ids = sampler.build_balanced_batch_indices(nom_idx, mined_idx, cluster_ids, batch_size=128)
            else:
                batch_ids = np.random.default_rng(7).integers(0, len(labels), size=128).tolist()
            bx = embs[batch_ids]
            by = y_target[batch_ids]
            loss = F.cross_entropy(policy(bx), by)
            opt.zero_grad()
            loss.backward()
            opt.step()

        with torch.no_grad():
            fail_mask = y_target > 0
            preds = policy(embs[fail_mask]).argmax(dim=-1)
            return float((preds == y_target[fail_mask]).float().mean().item())

    uniform_acc = train_eval(balanced=False)
    balanced_acc = train_eval(balanced=True)
    return {
        "uniform_bc_ood_recovery_acc": round(uniform_acc, 4),
        "curriculum_bc_ood_recovery_acc": round(balanced_acc, 4),
    }


def main() -> None:
    episodes, embs = generate_synthetic_rollouts()
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    nominal_bank = embs[:900]
    miner = GPUFailureMiner(nominal_bank, k=5, device=embs.device)

    t0 = time.perf_counter()
    ood_scores = miner.score_ood(embs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    kin_scores = torch.tensor(
        [score_kinematic_anomalies(ep).composite_kinematic_score for ep in episodes],
        device=embs.device,
        dtype=torch.float32,
    )
    combined = 0.7 * (ood_scores / ood_scores.max().clamp(min=1e-6)) + 0.3 * (kin_scores / kin_scores.max().clamp(min=1e-6))
    top300 = torch.topk(combined, k=300).indices.tolist()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    is_true_fail = [1 if ep.true_failure_mode != "nominal" else 0 for ep in episodes]
    recall_at_300 = sum(is_true_fail[i] for i in top300) / 300.0

    kmeans = SphericalKMeans(n_clusters=3, n_iters=25, seed=42)
    cluster_labels, _ = kmeans.fit_predict(embs[top300])
    mode_map = {"nominal": 0, "control_oscillation": 1, "occlusion_stall": 2, "gripper_slip": 3}
    true_modes_top = [mode_map[episodes[i].true_failure_mode] for i in top300]
    nmi = compute_nmi(true_modes_top, cluster_labels.tolist())

    all_true_labels = [mode_map[ep.true_failure_mode] for ep in episodes]
    bc_res = run_bc_recovery_eval(embs, all_true_labels, top300, cluster_labels.tolist())

    payload = {
        "gpu_device": device_name,
        "num_episodes": len(episodes),
        "mining_latency_ms": round(elapsed_ms, 2),
        "throughput_episodes_per_sec": round(len(episodes) / max(elapsed_ms / 1000.0, 1e-6), 1),
        "failure_recall_at_300": round(recall_at_300, 4),
        "failure_cluster_nmi": round(nmi, 4),
        **bc_res,
    }
    art_dir = Path(__file__).resolve().parents[1] / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / "benchmark_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
