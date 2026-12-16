import numpy as np
import torch

from embodied_failure_miner.curriculum_sampler import CurriculumReplaySampler
from embodied_failure_miner.gpu_ood_cluster import GPUFailureMiner, SphericalKMeans
from embodied_failure_miner.kinematic_detectors import TrajectoryEpisode, score_kinematic_anomalies


def test_kinematic_detectors_separate_oscillation_stall_and_slip():
    T, D = 20, 4
    t = np.linspace(0, 1, T)[:, None]
    goal = np.array([1.0, 0.0, 0.0])

    nom = TrajectoryEpisode("nom", np.repeat(t, D, axis=1), np.hstack([t, np.zeros((T, 2))]), np.ones(T) * 5.0, goal)
    osc = TrajectoryEpisode("osc", np.sin(np.arange(T)[:, None] * 2.5), np.hstack([t, np.zeros((T, 2))]), np.ones(T) * 5.0, goal)
    slip = TrajectoryEpisode("slip", np.repeat(t, D, axis=1), np.hstack([t, np.zeros((T, 2))]), np.array([5.0]*10 + [0.1]*10), goal)

    r_nom = score_kinematic_anomalies(nom)
    r_osc = score_kinematic_anomalies(osc)
    r_slip = score_kinematic_anomalies(slip)

    assert r_osc.jerk_score > r_nom.jerk_score * 5.0
    assert r_slip.slip_score > 4.0
    assert r_nom.composite_kinematic_score < r_osc.composite_kinematic_score


def test_gpu_ood_miner_and_spherical_kmeans():
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    torch.manual_seed(0)
    nominal = torch.randn((64, 32), device=device) * 0.05 + torch.tensor([1.0] + [0.0] * 31, device=device)
    outliers = torch.randn((16, 32), device=device) * 0.05 + torch.tensor([0.0, 1.0] + [0.0] * 30, device=device)

    miner = GPUFailureMiner(nominal, k=5, device=device)
    nom_scores = miner.score_ood(nominal[:8])
    out_scores = miner.score_ood(outliers[:8])
    assert float(out_scores.mean()) > float(nom_scores.mean()) + 0.5

    km = SphericalKMeans(n_clusters=2, n_iters=10, seed=1)
    labels, _ = km.fit_predict(torch.cat([nominal[:16], outliers[:16]], dim=0))
    assert labels[:16].unique().numel() == 1
    assert labels[16:].unique().numel() == 1
    assert int(labels[0]) != int(labels[16])


def test_curriculum_sampler_balances_rare_clusters():
    sampler = CurriculumReplaySampler(failure_ratio=0.5, seed=9)
    batch = sampler.build_balanced_batch_indices(
        nominal_indices=[0, 1, 2, 3],
        failure_indices=[10, 11, 12, 13, 14, 15],
        failure_cluster_ids=[0, 0, 0, 0, 1, 2],
        batch_size=12,
    )
    assert len(batch) == 12
    assert 14 in batch and 15 in batch  # Rare failure clusters receive equal round-robin slots
