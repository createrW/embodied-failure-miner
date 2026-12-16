"""PyTorch CUDA OOD k-NN cosine scorer and Spherical K-Means++ failure clusterer."""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn.functional as F


class GPUFailureMiner:
    """Scores rollout embeddings against a nominal demonstration manifold on CUDA."""

    def __init__(self, nominal_embeddings: torch.Tensor, k: int = 5, device: str | torch.device | None = None):
        self.device = torch.device(device) if device is not None else (
            torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        )
        self.k = k
        nom = nominal_embeddings.to(device=self.device, dtype=torch.float32)
        self.nominal_norm = F.normalize(nom, p=2, dim=-1)

    @torch.no_grad()
    def score_ood(self, query_embeddings: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        """Returns 1 - mean(top-k cosine similarity) in [0, 2] on GPU."""
        q = F.normalize(query_embeddings.to(device=self.device, dtype=torch.float32), p=2, dim=-1)
        scores = []
        k_eff = min(self.k, self.nominal_norm.shape[0])
        for start in range(0, q.shape[0], batch_size):
            chunk = q[start : start + batch_size]
            sim = chunk @ self.nominal_norm.T
            topk_sim, _ = torch.topk(sim, k=k_eff, dim=-1)
            scores.append(1.0 - topk_sim.mean(dim=-1))
        return torch.cat(scores, dim=0)


class SphericalKMeans:
    """GPU-accelerated Spherical K-Means++ for clustering long-tail OOD failure modes."""

    def __init__(self, n_clusters: int = 4, n_iters: int = 25, seed: int = 42):
        self.n_clusters = n_clusters
        self.n_iters = n_iters
        self.seed = seed
        self.centroids: torch.Tensor | None = None

    @torch.no_grad()
    def fit_predict(self, embeddings: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = F.normalize(embeddings.float(), p=2, dim=-1)
        n = x.shape[0]
        k = min(self.n_clusters, n)
        gen = torch.Generator(device=x.device).manual_seed(self.seed)

        # Deterministic k-means++ seeding on cosine distance
        first = int(torch.randint(0, n, (1,), generator=gen, device=x.device).item())
        centroids = [x[first]]
        for _ in range(1, k):
            c_mat = torch.stack(centroids, dim=0)
            max_sim, _ = (x @ c_mat.T).max(dim=-1)
            dist = torch.clamp(1.0 - max_sim, min=1e-6)
            probs = dist / dist.sum()
            nxt = int(torch.multinomial(probs, 1, generator=gen).item())
            centroids.append(x[nxt])
        c_mat = F.normalize(torch.stack(centroids, dim=0), p=2, dim=-1)

        labels = torch.zeros(n, dtype=torch.long, device=x.device)
        for _ in range(self.n_iters):
            sims = x @ c_mat.T
            labels = sims.argmax(dim=-1)
            new_c = []
            for cid in range(k):
                mask = labels == cid
                if mask.any():
                    new_c.append(F.normalize(x[mask].mean(dim=0, keepdim=True), p=2, dim=-1).squeeze(0))
                else:
                    new_c.append(c_mat[cid])
            c_mat = torch.stack(new_c, dim=0)

        self.centroids = c_mat
        return labels, c_mat
