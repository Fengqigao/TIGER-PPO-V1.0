# TIGER-PPO

**Energy-aware AI workload scheduling with reinforcement learning and Kubernetes.**

TIGER-PPO is a research prototype that explores how AI training workloads can be scheduled around renewable energy availability and time-varying electricity prices while respecting GPU capacity and service-level objectives.

Research by Fengqi Gao, Southern Methodist University.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB) ![PyTorch](https://img.shields.io/badge/PyTorch-Deep_RL-EE4C2C) ![Kubernetes](https://img.shields.io/badge/Kubernetes-kind-326CE5) ![Docker](https://img.shields.io/badge/Docker-2496ED) ![Version](https://img.shields.io/badge/Release-v1.0-087E75)

## Project highlights

- **Machine learning:** GNN-GRU workload encoding, photovoltaic quantile forecasting, masked decision-making, and Proximal Policy Optimization (PPO).
- **Systems engineering:** Kubernetes job admission controller with capacity-aware queuing, Dockerized workloads, and a Kubernetes cluster with 56 KWOK virtual workers, eight advertised GPUs each, and native scheduler placement.
- **Energy optimization:** compares four scheduling policies using historical workload, solar generation, and electricity price data.
- **Full-stack monitoring:** browser-based dashboard for job status, resource allocation, forecasts, electricity costs, and CSV/JSON exports.
- **Reproducible evaluation:** 96 completed simulation runs across four seasons, two workload levels, and three random seeds, plus 19 passing automated tests.

## Architecture

```mermaid
flowchart LR
    A[Workload history] --> B[GNN-GRU state encoder]
    C[PV and tariff data] --> D[PV forecasting]
    B --> E[PPO scheduling policy]
    D --> E
    E --> F[Capacity-aware job admission]
    F --> G[448-GPU trace simulator]
    H[Virtual GPU workload] --> I[Kubernetes admission controller]
    I --> J[Native Kubernetes scheduler]
    J --> L[56 KWOK GPU workers]
    L --> K[Web dashboard]
    G --> K[Web dashboard]
    J --> K
```

The research simulator evaluates learned scheduling decisions at 448-GPU capacity. The Kubernetes prototype uses real Kubernetes API Node, Job and Pod objects, native scheduler binding and KWOK-simulated pod execution on a local kind host cluster. A learned-policy integration interface supports inference with compatible GPU resources and live telemetry.

## Evaluation

The evaluation uses MIT Supercloud historical workloads, Dallas solar observations, and ERCOT typical electricity prices. Four policies are evaluated over 24 matched scenarios, producing **96 completed runs** and **71,904 completed job executions** including repeated workloads across policies. Peak simulated utilization reached 448 GPUs without capacity violations.

| Policy | Mean electricity cost (USD) | Mean wait (min) | Cost savings vs. FIFO |
| --- | ---: | ---: | ---: |
| FIFO | 25.5300 | 3.282 | baseline |
| Cost-only | 25.5300 | 3.282 | -0.0002% |
| Frozen PPO | 25.5307 | 3.281 | -0.0028% |
| Joint PPO | **25.5139** | 3.710 | **+0.0631%** |

Joint PPO achieved the lowest mean electricity cost, with a 13.05% increase in mean waiting time. Mean SLA violation rate was 0.3495% for all four policies. The cost difference was not statistically significant (seed-block exact two-sided test, p = 0.25), motivating further optimization of the cost-delay trade-off.

## Kubernetes scheduling validation

The selected FIFO, Cost-only, Frozen PPO or Joint PPO admission controller releases suspended Jobs; their GPU requests are split into equal-size Pods (at most eight GPUs each). Kubernetes `default-scheduler` selects the workers and enforces `nvidia.com/gpu` allocatable capacity. KWOK simulates Node heartbeats and Pod lifecycle, including the configured execution duration. The dashboard reads actual Pod bindings and resource requests. Learned-policy submissions use the verified checkpoint (when the external research inputs are configured), held-out spring PV observations, and known tariff profiles at a 60× simulation clock. Custom job metadata and GPU power telemetry are represented as unknown/missing.

A live saturation test allocated 448/448 GPUs across all 56 workers with 56 Pods, queued a third workload, then completed all three Jobs with zero failures. A separate nine-GPU Pod was rejected by the scheduler because every worker had only eight GPUs.

## Web dashboard

The local dashboard provides cluster topology, job submission and logs. Historical Replay configures experiments and inspects individual scheduling scenarios; Performance Analysis uses the same validated 96-run benchmark for paired cost, wait, SLA, PV share, forecast accuracy, seed-block inference, and filtered result exports.

### Live Kubernetes cluster

![Live Kubernetes cluster overview showing 56 ready workers and 448 allocated virtual GPUs](docs/screenshots/cluster-overview.png)

### Historical replay and performance analysis

![Historical replay showing 96 completed scenarios and solar forecasting](docs/screenshots/historical-replay.png)

![Validated performance analysis and matched policy comparison](docs/screenshots/performance-analysis.png)

Screenshots captured from the running English dashboard. The cluster screenshot shows 448/448 GPUs bound across 56 KWOK workers; historical replay shows the completed research experiments.

## Quick start

Prerequisites: Python 3.10+, Docker, [kind](https://kind.sigs.k8s.io/docs/user/quick-start/), and [kubectl](https://kubernetes.io/docs/tasks/tools/).

From the repository root, create the local Kubernetes host cluster and deploy the virtual GPU workers:

```bash
kind create cluster --name tiger-ppo --config k8s/kind-local.yaml
docker build -t tiger-ppo-workload:local .
kind load docker-image tiger-ppo-workload:local --name tiger-ppo
kubectl --context kind-tiger-ppo apply -f k8s/namespace.yaml
python -m tiger_ppo.virtual_k8s
python -m tiger_ppo.k8s_demo --capacity 448 --virtual-gpu
```

Start the dashboard:

```bash
python -m tiger_ppo.web_console
```

Open **http://127.0.0.1:8765/**.

For the research simulation, install the optional dependencies:

```bash
python -m pip install -e ".[research]"
python -m research.smoke_replay
```

Full historical evaluation requires the matching trained checkpoint and external datasets. See the [technical guide](docs/TECHNICAL_GUIDE.md) for configuration, replication, and deployment details, or the [Chinese quick start](START_HERE_CN.md).

## Repository layout

| Path | Purpose |
| --- | --- |
| `scheduler_modules/` | Forecasting, environment, neural models, PPO training |
| `tiger_ppo/` | Kubernetes controller, policy inference, replay API, web dashboard |
| `research/` | Experiment orchestration, validation, statistical analysis |
| `k8s/` | Cluster and workload manifests |
| `scripts/` | Local setup and console launch |
| `tests/` | Automated verification |
| `.github/workflows/` | Continuous integration |

## Technology stack

Python · PyTorch · NumPy · Pandas · Kubernetes · KWOK · Docker · JavaScript · HTML/CSS · GitHub Actions

## Project status

V1.0 is a validated research and engineering prototype. Future work includes reward optimization, broader evaluation across workload conditions, and testing on physical GPU infrastructure.
