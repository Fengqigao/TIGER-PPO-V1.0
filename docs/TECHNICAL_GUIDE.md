# TIGER-PPO v1.0 — Technical Guide

For the current KWOK-backed 56-worker deployment, use the main [README](../README.md). CPU-only commands and four-slot acceptance records below describe the legacy demonstration path.

Telemetry-informed renewable-aware scheduling of AI training jobs.
Original research code: Fengqi Gao, Southern Methodist University.

> **Status:** Local v1.0 engineering acceptance passed, including trained checkpoint
> inference and a real three-node kind cluster.
> The CPU Kubernetes demo uses four logical admission slots and FIFO. A separate
> learned-policy attachment interface requires matching GPU resources and causal
> live measurements. The CPU demonstration and policy hook passed real cluster tests.

## Local Web console (v1.0)

With Docker Desktop and the `kind-tiger-ppo` cluster running, launch from the repository root:

```powershell
.\scripts\start-console.ps1
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). The console binds to loopback and uses the dedicated `kind-tiger-ppo` context and `tiger-ppo-demo` namespace. It polls real Job/Pod/Node records, submits suspended CPU Jobs and runs the original first-feasible admission controller in a background thread. The task list includes status, assigned node and Pod logs. A single batch runs at a time under the four-slot limit. Keep the console process running until the batch completes.

The research page compares FIFO, Cost-only, Frozen PPO and Joint PPO using historical summaries, energy metrics, PV forecast errors and optional typical electricity tariff data. The launch script detects the local research layout; other installations can pass `-Results <directory>` and `-Prices <CSV>` explicitly. CPU submission enables FIFO; learned policies require matching GPU infrastructure and causal telemetry.

Acceptance: all 18 unit tests passed. Browser submission `web-6b5998a6` created four real Jobs, all Complete; maximum reserved slots 4/4, failures 0. Web events are stored locally in `outputs/web-events.jsonl`.

## Architecture

```mermaid
flowchart TD
  A[Historical traces + PV data] --> B[Original TIGER-PPO research modules]
  B --> C[JointEnv trace replay]
  D[Local JSON workload] --> E[Host-side admission controller]
  E --> F[Available logical slots + first feasible job]
  F --> G[Kubernetes suspended Jobs]
  G --> H[Native Kubernetes placement]
  H --> I[CPU demo workloads]
  I -->|Job terminal status| E
  B -. verified checkpoint and causal observation adapter .-> E
```

The research problem determines **when to admit a job**. Kubernetes decides
where to place the pod. No node-level GPU optimization is added.

## Quick start (Windows PowerShell, Linux or macOS)

Prerequisites: Python 3.10+, Docker running Linux containers, kind, kubectl.
On Windows, Docker Desktop with the WSL2 backend is a common choice.
For install instructions use the official pages:
[Docker](https://docs.docker.com/get-docker/),
[kind](https://kind.sigs.k8s.io/docs/user/quick-start/),
[kubectl](https://kubernetes.io/docs/tasks/tools/).

Run the commands from the project directory. No administrator access is needed
by this project beyond a working Docker/Kubernetes setup.

```powershell
docker version
kind version
kubectl version --client
python --version
```

### 1. Offline checks (no cluster or dependencies required)

```powershell
python -m unittest discover -s tests -v
python -m tiger_ppo.k8s_demo --dry-run
```

### 2. Create a disposable cluster and load the CPU workload image

```powershell
kind create cluster --name tiger-ppo --config k8s/kind-local.yaml
kubectl --context kind-tiger-ppo get nodes
docker build -t tiger-ppo-workload:local .
kind load docker-image tiger-ppo-workload:local --name tiger-ppo
kubectl --context kind-tiger-ppo apply -f k8s/namespace.yaml
```

The supplied kind config creates a control plane and two workers. If a laptop
cannot support three virtual nodes, create a default single-node kind cluster
instead (omit the config). The admission logic is independent of physical nodes.
The Docker build needs access to the Python base image.

### 3. Submit and dispatch the demo jobs

```powershell
python -m tiger_ppo.k8s_demo --capacity 4 --workload examples/workload.json
```

In a second terminal, watch actual Kubernetes objects:

```powershell
kubectl --context kind-tiger-ppo -n tiger-ppo-demo get jobs -w
kubectl --context kind-tiger-ppo -n tiger-ppo-demo get pods -o wide
```

The controller creates **suspended** Jobs. It admits the first feasible queued
job while total reserved logical slots remain within capacity. A released job
reserves slots even when its pod is still Pending. Complete/Failed Jobs release
slots. It will not suspend running jobs or decide their node placement.
Log entries report admission events and terminal Job counts.
Only one controller/run at a time is supported; avoid editing Job specs while
it runs. This is not a production concurrency/HA implementation.

### 4. Inspect or clean up

```powershell
kubectl --context kind-tiger-ppo -n tiger-ppo-demo get jobs
kubectl --context kind-tiger-ppo -n tiger-ppo-demo get pods -o wide
```

For an individual job, use `kubectl --context kind-tiger-ppo -n tiger-ppo-demo logs job/JOB_NAME`
(replace JOB_NAME with a name shown by get jobs). If a run times out, inspect
the Pods and Jobs before restarting. To delete **only the disposable cluster
created for this demo**, explicitly run:

```powershell
kind delete cluster --name tiger-ppo
```

## Original research code

| Module | Role |
|---|---|
| `scheduler_modules/joint_data.py` | Trace preprocessing, metadata, workload and energy inputs |
| `scheduler_modules/joint_env.py` | Trace-replay simulator |
| `scheduler_modules/joint_model.py` | GNN-GRU, PV prediction, planner, masked actor and critics |
| `scheduler_modules/joint_train.py` | Rollout, GAE, PPO updates, pretraining |
| `scheduler_modules/energy_forecast.py` | Energy source loading and forecasting methods |

Install research dependencies only if needed (PyTorch download can be large):

```powershell
python -m pip install -e ".[research]"
python -m research.smoke_replay
```

The optional synthetic script initializes an **untrained** original model and
runs synthetic FIFO, Cost-only and Joint replay separately from Kubernetes.
It is an interface smoke test with synthetic untrained inputs. It
requires PyTorch and passed locally.
Original research files use relative imports; import them from `scheduler_modules`,
rather than invoking individual files directly.

### Original training and evaluation entrypoint

The supplied `whole_job_gnn_rl.py` and five original `scheduler_modules/*.py`
files are byte-for-byte copies. The original directory layout is retained
because the entrypoint hashes source filenames and contents. This preserves
the hash for these supplied sources, but the hash in a prior run may differ
if that run used another source version.

```powershell
python -m pip install -e ".[research]"
python whole_job_gnn_rl.py --help
python -m research.inspect_checkpoint "D:/path/to/joint_checkpoint.pt"
```

The inspector uses PyTorch restricted loading (weights_only=True) and reports
the configuration, partitions and policy states without printing tensor
contents. Only inspect checkpoints from your own trusted experiments. The
legacy --legacy path requires an additional legacy script not supplied here.

For actual evaluation, use --stage evaluate --checkpoint and the same
--job-dataset directory (job_dataset.json plus power_curves/) or --gpu-dir
and --metrics; supply the same PV CSV, price profile CSV and matching original
configuration. Always use a new --output directory. The matching historical files were verified locally with the restricted loader below.

## Verify existing checkpoint and replay

From the project root with a Python 3.12 virtual environment:

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe numpy pandas torch --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m research.smoke_replay
.\.venv\Scripts\python.exe -m research.verify_checkpoint <checkpoint> <dataset-directory> <pv-csv> <price-csv>
```

The four positional arguments point to your original, trusted files. The script
uses `weights_only=True`, validates the exact source fingerprint, verifies every
trace file against its manifest, reconstructs the split, metadata and historical
bank, verifies seasonal source hashes, strictly loads each learned policy and
runs a deterministic small held-out replay. It also checks the online adapter
against the offline observation and logits. It performs no training.

## Learned policy attachment

`dispatch` independently checks capacity before releasing a Job. The CLI accepts
`fifo`, `cost_only`, `frozen` and `joint`. The trained model requires its original
448-GPU capacity and compatible GPU workload; the four-slot CPU demo uses FIFO.
Existing Jobs must use the demo part-of and run labels, unique integer order and
positive slots annotations, and GPU requests matching the slots annotation.
The attach mode operates on existing Jobs in the named context and namespace.

```powershell
.\.venv\Scripts\python.exe -m tiger_ppo.k8s_demo --attach --run-id my-run --context my-context --namespace my-namespace --capacity 448 --policy joint --checkpoint <checkpoint> --dataset <dataset-directory> --pv-csv <pv-csv> --price-csv <price-csv> --snapshot <live-json-file> --timeout 86400
```

An external measurement producer must write the snapshot atomically with these
fields. Values must be available at `observed_at` (ISO 8601 with timezone).

- `observed_at`, `day_minutes` (local tariff clock, minutes of day).
- `pv_history_watts` (48 chronological, completed half-hour observations),
  `daily_prices_usd_kwh` (48 known typical tariff values), `pv_scale_watts`
  and `price_scale_usd_kwh` (normalization from the matching historical season).
- `jobs` mapping Kubernetes Job names to known `family` and `model` metadata,
  plus optional `power_watts` arrays (aggregate observed one-minute samples,
  with JSON null for missing samples).

A stale snapshot or incompatible capacity fails closed. Model actions map to
Job names; a wait lasts one trained 60-second slot, with an SLA guard override.
Pending admissions reserve their annotated GPU capacity. Pending elapsed time is
zero until Kubernetes reports a running container start time. The snapshot interface has no
future job duration, completion time or future measured power fields. The energy
plan uses explicitly known tariffs and model-predicted renewable supply.
Live telemetry acquisition and a real matching GPU cluster are outstanding.

## Local validation

- Python 3.12.16, PyTorch 2.16.0+cpu, NumPy 2.5.5, Pandas 3.1.2.
- Original five research source files and main source match the historical
  checkpoint fingerprint `66823e39f43db5c005f96ed0bc9ffd2eba7846775de22989608b100dae601ab5`.
- The 60-episode historical checkpoint has 1,199 history, 917 training,
  312 validation and 595 test jobs; all 3 learned state dictionaries loaded.
- Spring held-out smoke replay (0.25-hour arrival window, load 0.7, seed 101)
  completed 4 jobs for each of cost-only, frozen and joint. All selected
  feasible actions, and repeated logits and adapted logits matched.
- 10 unit tests, compileall, dry-run, and synthetic untrained replay passed.
- Historical 96-evaluation results have 24 matched scenarios and name the
  pilot checkpoint in the recorded run configuration. Its current file hash
  differs from the 60-episode checkpoint, and the pilot source fingerprint differs from the current code. At load 0.9 the mean bill across
  scenarios was $29.081626 FIFO and $29.070029 Joint (~0.04% lower); mean wait
  was 5.79 and 6.00 minutes respectively. These are historical replay results.
- Docker Desktop 4.103.0, Linux Engine 29.10.2, WSL 3.0.5.0,
  kind v0.33.0, kubectl v1.38.0 and Kubernetes v1.37.0 passed local setup.
  Docker's application and WSL virtual disks reside on a non-system drive.
- The `kind-tiger-ppo` cluster has one control plane and two workers, all Ready.
  The Docker CPU workload image built and loaded into all three kind nodes.
  Run `demo-d3c00b66` completed all four Jobs and all four Pods, with zero
  failures and peak reserved capacity of 4/4 logical slots.
- Run `policy-9bf85528` exercised a replaceable policy against actual Kubernetes
  Jobs. It deliberately waited for two controller polls and selected the second
  queued Job first; both Jobs completed, with a peak reservation of 3/4 slots.
  Repeat this interface test after the CPU demo using:

  ```powershell
  .\.venv\Scripts\python.exe -m research.verify_k8s_policy
  ```

- Local acceptance evidence is in `outputs/` (`kind-acceptance.log`,
  `kind-nodes.json`, `kind-jobs.json`, `kind-pods.json`, `kind-workload-logs.txt`,
  `kind-policy-verification.jsonl`, `checkpoint-adapter-verification.jsonl`).
  The output directory is ignored by Git.
- The physical video adapter is Radeon RX 580 and CPU PyTorch reports CUDA
  unavailable. A live 448-GPU deployment and physical power telemetry require
  matching GPU infrastructure and a real measurement source. These are outside
  the local CPU acceptance boundary; the learned-policy inference is verified
  on held-out historical trace inputs.

## GitHub publication

The engineering branch is committed locally. After checking research ownership,
data-sharing and coauthor requirements, create a **private** repository on
GitHub and connect its URL:

```powershell
git init
git add .
git commit -m "TIGER-PPO v1.0 engineering starter"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

Replace the example URL. No remote was created or pushed by the packaging step.
No open-source license is assigned without the owner's approval. The manuscript,
trace datasets, credentials and model weights are intentionally not included.

## 448 GPU historical replay console

Use the **Historical Replay** tab to select individual or all four policies, seasons and the arrival window. The full comparison uses 24-hour arrivals, loads 0.7/0.9, seeds 102–104, and all four seasons (96 policy runs). It executes the unchanged original deterministic rollout with the verified 60-episode checkpoint. FIFO uses the checkpoint PV head for diagnostic display only. The live trace shows historical solar observations, causal quantile predictions, tariff, reservations and accumulated bill. Output CSV/JSON and JSONL events are stored under outputs/; matched differences are computed only for completed paired scenarios. A shorter spring replay with 0.25-hour arrivals, load 0.7 and seed 101 completed all four policies. The full experiment is independent of Kubernetes and may take substantial CPU time.

For long replay runs, `research.supervise_replay` monitors the three dedicated paired shards and resumes from fully emitted result events. The optional inference-only history cache is enabled for recovered runs only after `research.verify_history_cache` has verified all three learned policies on a complete 24-hour paired scenario. Fixed historical graph embeddings are reused, with original-model checks every 100 decisions and original inference at near-ties. A failed numerical audit restarts the current scenario without the cache. The research source files and checkpoint weights remain unchanged.

## Completed 448 GPU evaluation

The separately distributed local experiment artifact `outputs/full448-validated/` contains the complete 96-run (24 paired scenarios) evaluation of the 60-episode checkpoint, including `results.csv`, `summary.csv`, `paired.csv`, `seed_block_statistics.csv`, `validation.json`, `trace_validation.json`, `events.jsonl`, and `REPORT_CN.md`. Select `full448-validated` in the replay console. Independent validation confirmed 71,904 completed start events and no capacity violation, with a peak of 448/448. The final replay used exact ordered-batch history memoization and bitwise-verified CPU interpolation on recovered processes. Source research fingerprints and checkpoints are unchanged.

### Reproduce on another machine

Install the source package from the repository root with `python -m pip install -e ".[research]"`. For the console replay, supply the trusted checkpoint and matching data files using the following environment variables before starting `python -m tiger_ppo.web_console`:

| Variable | Required input |
|---|---|
| `TIGER_CHECKPOINT` | Trained joint checkpoint (.pt) |
| `TIGER_DATASET` | Historical workload dataset directory |
| `TIGER_PV_CSV` | Historical PV observations CSV |
| `TIGER_PRICE_CSV` | Seasonal electricity-price profiles CSV |

The replay console is independent of Kubernetes. Historical evaluation requires these external inputs. The source distribution excludes the original unpublished traces, checkpoint, local environments and generated experiment records. For an existing approved results artifact, place its `full448-validated` directory under `outputs/` before launching the console. The complete experiment is a simulation of 448 GPU capacity, not a physical 448-GPU cluster deployment.
