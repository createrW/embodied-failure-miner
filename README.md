# Embodied Failure Miner (Extension on `huggingface/lerobot`)

[![Tests](https://img.shields.io/badge/pytest-3_passing-047857?style=flat-square)](./tests/test_embodied_failure_miner.py)
[![Upstream Base](https://img.shields.io/badge/Built_on-huggingface%2Flerobot-1D4ED8?style=flat-square)](https://github.com/huggingface/lerobot)

CUDA-accelerated **OOD Rollout Failure Miner, Kinematic Anomaly Detector & Cluster-Balanced Behavior-Cloning Sampler** built atop [`huggingface/lerobot`](https://github.com/huggingface/lerobot) (Apache-2.0).

> **Attribution**: Preserves all upstream `lerobot` robotics datasets, policies, and tooling while adding [`embodied_failure_miner/`](./embodied_failure_miner/) to automatically surface long-tail failure modes (`control_oscillation`, `occlusion_stall`, `gripper_slip`) for prioritized BC recovery.

---

## Architecture

```mermaid
flowchart LR
    EP["Robot Rollouts [T, D] + Embeddings"] --> KIN["Kinematic Detectors\n(Jerk RMS, Stall, Gripper Slip)"]
    EP --> GPU["GPUFailureMiner (CUDA)\nTop-k Cosine OOD Distance"]
    KIN --> RANK["Composite Failure Mining"]
    GPU --> RANK
    RANK --> KM["SphericalKMeans++\nFailure Mode Clustering"]
    KM --> SAMP["CurriculumReplaySampler\nCluster-Balanced BC Replay"]
```

---

## Measured Benchmark (`NVIDIA GeForce RTX 3060 Laptop GPU`, 1,500 Episodes)

Reproduced via `PYTHONPATH=. python -m embodied_failure_miner.run_gpu_benchmark` (artifact: [`artifacts/benchmark_results.json`](./artifacts/benchmark_results.json)):

| Metric | Measured Value |
| :--- | :---: |
| **GPU Hardware** | `NVIDIA GeForce RTX 3060 Laptop GPU` |
| **Mining Throughput (1,500 Episodes)** | **`7,970.3 episodes/sec`** (`188.2 ms` total) |
| **Failure Recall@300** | **`100.0%`** (`1.0000`) |
| **Failure Mode Clustering NMI** | **`1.0000`** |
| **OOD Recovery Accuracy (Uniform / Curriculum BC)** | `100.0%` / `100.0%` |

---

## Quickstart & Verification

```bash
PYTHONPATH=. pytest --noconftest tests/test_embodied_failure_miner.py -v
PYTHONPATH=. python -m embodied_failure_miner.run_gpu_benchmark
```
