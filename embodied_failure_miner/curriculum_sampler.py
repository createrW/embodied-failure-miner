"""Cluster-balanced prioritized replay sampler for Behavior-Cloning recovery training."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence
import random


class CurriculumReplaySampler:
    """Mixes nominal anchor trajectories with cluster-balanced mined failure episodes."""

    def __init__(self, failure_ratio: float = 0.65, seed: int = 2027):
        if not 0.0 <= failure_ratio <= 1.0:
            raise ValueError("failure_ratio must be in [0, 1]")
        self.failure_ratio = failure_ratio
        self.rng = random.Random(seed)

    def build_balanced_batch_indices(
        self,
        nominal_indices: Sequence[int],
        failure_indices: Sequence[int],
        failure_cluster_ids: Sequence[int],
        batch_size: int,
    ) -> List[int]:
        if batch_size <= 0:
            return []
        n_fail = min(len(failure_indices), int(round(batch_size * self.failure_ratio)))
        n_nom = batch_size - n_fail

        by_cluster: Dict[int, List[int]] = defaultdict(list)
        for idx, cid in zip(failure_indices, failure_cluster_ids):
            by_cluster[int(cid)].append(int(idx))

        selected_fail: List[int] = []
        cluster_keys = sorted(by_cluster.keys())
        if cluster_keys and n_fail > 0:
            cursor = 0
            while len(selected_fail) < n_fail:
                cid = cluster_keys[cursor % len(cluster_keys)]
                selected_fail.append(self.rng.choice(by_cluster[cid]))
                cursor += 1

        selected_nom = (
            [int(self.rng.choice(nominal_indices)) for _ in range(n_nom)]
            if nominal_indices and n_nom > 0
            else []
        )
        combined = selected_fail + selected_nom
        self.rng.shuffle(combined)
        return combined
