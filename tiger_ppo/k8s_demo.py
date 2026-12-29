"""Host-side admission controller for a disposable local kind cluster.

Logical slots only. Kubernetes executes CPU demo jobs and places pods.
No learned energy policy, GPU emulation, or measured energy saving is claimed.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import re
import subprocess
import time
import uuid
from pathlib import Path


LABEL = "app.kubernetes.io/part-of=tiger-ppo"
RUN_LABEL = "tiger-ppo/run"
SLOTS = "tiger-ppo/slots"
ORDER = "tiger-ppo/order"
IMAGE = "tiger-ppo-workload:local"


@dataclass(frozen=True)
class Workload:
    name: str
    slots: int
    seconds: int


def load_workload(path: Path, capacity: int) -> list[Workload]:
    return validate_workload(json.loads(path.read_text(encoding="utf-8")), capacity)


def validate_workload(raw, capacity: int) -> list[Workload]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("Workload must be a nonempty JSON array.")
    jobs = []
    names = set()
    for row in raw:
        w = Workload(**row)
        if (not isinstance(w.name, str) or len(w.name) > 38
                or not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", w.name)
                or w.name in names):
            raise ValueError(f"Invalid or duplicate name: {w.name}")
        if type(w.slots) is not int or not 1 <= w.slots <= capacity:
            raise ValueError(f"Invalid slots for {w.name}; must fit capacity.")
        if type(w.seconds) is not int or not 1 <= w.seconds <= 3600:
            raise ValueError(f"Invalid seconds for {w.name}.")
        names.add(w.name)
        jobs.append(w)
    return jobs


def make_job(w: Workload, order: int, run: str, namespace: str) -> dict:
    labels = {"app.kubernetes.io/part-of": "tiger-ppo", RUN_LABEL: run}
    return {
        "apiVersion": "batch/v1", "kind": "Job",
        "metadata": {"name": f"{run}-{w.name}", "namespace": namespace,
                     "labels": labels, "annotations": {SLOTS: str(w.slots), ORDER: str(order)}},
        "spec": {"suspend": True, "backoffLimit": 0,
                 "template": {"metadata": {"labels": labels}, "spec": {
                     "restartPolicy": "Never",
                     "containers": [{"name": "workload", "image": IMAGE,
                         "imagePullPolicy": "Never", "args": ["--seconds", str(w.seconds)],
                         "resources": {"requests": {"cpu": "100m", "memory": "64Mi"},
                                       "limits": {"cpu": "500m", "memory": "128Mi"}}}]
                 }}}
    }


def terminal(job: dict) -> str | None:
    for c in job.get("status", {}).get("conditions", []):
        if c.get("status") == "True" and c.get("type") in {"Complete", "Failed"}:
            return c["type"]
    return None


def slots(job: dict) -> int:
    return int(job["metadata"]["annotations"][SLOTS])


def first_feasible(jobs: list[dict], capacity: int) -> tuple[str | None, int]:
    """First fit by queue order. All admitted nonterminal jobs reserve slots."""
    if any(not 0 < slots(j) <= capacity for j in jobs if not terminal(j)):
        raise RuntimeError("Job slots must be positive and fit capacity.")
    used = sum(slots(j) for j in jobs if not terminal(j) and not j["spec"].get("suspend", False))
    if used > capacity:
        raise RuntimeError("Existing admission exceeds configured logical capacity.")
    free = capacity - used
    waiting = sorted((j for j in jobs if not terminal(j) and j["spec"].get("suspend", False)),
                     key=lambda j: int(j["metadata"]["annotations"][ORDER]))
    for j in waiting:
        if slots(j) <= free:
            return j["metadata"]["name"], free
    return None, free


class Kubectl:
    def __init__(self, context: str, namespace: str):
        self.prefix = ["kubectl", "--context", context, "-n", namespace]

    def call(self, *args, payload=None, timeout=45):
        result = subprocess.run([*self.prefix, *args], input=payload, text=True,
                                capture_output=True, check=True, timeout=timeout)
        return result.stdout

    def list_jobs(self, run: str):
        return json.loads(self.call("get", "jobs", "-l", f"{LABEL},{RUN_LABEL}={run}",
                                    "-o", "json"))["items"]

    def all_jobs(self):
        return json.loads(self.call("get", "jobs", "-l", LABEL, "-o", "json"))["items"]

    def running_start(self, name):
        pods = json.loads(self.call("get", "pods", "-l", f"batch.kubernetes.io/job-name={name}", "-o", "json"))["items"]
        starts = [container["state"]["running"]["startedAt"] for pod in pods
                  for container in pod.get("status", {}).get("containerStatuses", [])
                  if container.get("state", {}).get("running", {}).get("startedAt")]
        return min(starts, default=None)

    def create(self, jobs):
        self.call("create", "-f", "-", payload=json.dumps(
            {"apiVersion": "v1", "kind": "List", "items": jobs}))

    def release(self, name):
        self.call("patch", "job", name, "--type=merge", "-p",
                  json.dumps({"spec": {"suspend": False}}))


def dispatch(client, run: str, capacity: int, expected: int, timeout: float,
             interval: float = 1.0, emit=print, policy=first_feasible):
    """Single controller loop. Policy selects an eligible Job name or None."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        # Fail closed if another labelled run becomes active.
        jobs = client.all_jobs()
        other = [j for j in jobs if j["metadata"]["labels"].get(RUN_LABEL) != run and not terminal(j)]
        if other:
            raise RuntimeError("Another nonterminal demo run exists; only one run is supported.")
        jobs = [j for j in jobs if j["metadata"]["labels"].get(RUN_LABEL) == run]
        if len(jobs) != expected:
            raise RuntimeError("Run has missing or unexpected Jobs; stop admission.")
        states = [terminal(j) for j in jobs]
        if all(states):
            emit(json.dumps({"event": "finished", "run": run,
                             "complete": states.count("Complete"), "failed": states.count("Failed")}))
            return 0 if "Failed" not in states else 1
        name, _ = policy(jobs, capacity)
        # Independently validate custom policy decisions against capacity.
        _, free = first_feasible(jobs, capacity)
        if name is not None:
            chosen = next((j for j in jobs if j["metadata"]["name"] == name), None)
            if chosen is None or terminal(chosen) or not chosen["spec"].get("suspend", False) or slots(chosen) > free:
                raise RuntimeError("Policy selected an invalid or infeasible Job.")
            client.release(name)
            emit(json.dumps({"event": "released", "job": name, "free_slots_before": free,
                             "reserved_slots_after": capacity - free + slots(chosen)}))
        else:
            time.sleep(interval)
    raise TimeoutError("Dispatch timed out; inspect Jobs before restarting. No running Jobs were suspended.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workload", type=Path, default=Path("examples/workload.json"))
    p.add_argument("--capacity", type=int, default=4)
    p.add_argument("--context", default="kind-tiger-ppo")
    p.add_argument("--namespace", default="tiger-ppo-demo")
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--run-id", default=None)
    p.add_argument("--dry-run", action="store_true", help="Print generated manifests without kubectl.")
    p.add_argument("--virtual-gpu", action="store_true", help="Schedule virtual GPU requests using KWOK nodes")
    p.add_argument("--attach", action="store_true", help="Dispatch existing labelled Jobs; requires --run-id")
    p.add_argument("--policy", choices=["fifo", "cost_only", "frozen", "joint"], default="fifo")
    for flag in ("checkpoint", "dataset", "pv-csv", "price-csv", "snapshot"):
        p.add_argument("--" + flag, type=Path)
    args = p.parse_args(argv)
    if args.capacity < 1 or args.timeout <= 0:
        p.error("capacity and timeout must be positive")
    run = args.run_id or f"demo-{uuid.uuid4().hex[:8]}"
    if len(run) > 20 or not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", run):
        p.error("run-id must be a DNS label (max 20 characters)")
    try:
        if args.attach and (not args.run_id or args.dry_run):
            raise ValueError("--attach requires --run-id and an existing run")
        workloads = [] if args.attach else load_workload(args.workload, args.capacity)
        if args.virtual_gpu:
            from .virtual_k8s import make_gpu_job
            if args.attach or args.policy != "fifo":
                raise ValueError("Virtual GPU mode supports new FIFO Jobs")
            docs = [make_gpu_job(w, i, run, args.namespace) for i, w in enumerate(workloads)]
        else:
            docs = [make_job(w, i, run, args.namespace) for i, w in enumerate(workloads)]
        if args.dry_run:
            print(json.dumps({"apiVersion": "v1", "kind": "List", "items": docs}, indent=2))
            return 0
        policy = first_feasible
        if args.policy != "fifo":
            if not all((args.checkpoint, args.dataset, args.pv_csv, args.price_csv, args.snapshot)):
                raise ValueError("Learned policies require checkpoint, dataset, PV CSV, price CSV and live snapshot")
            from .policy_loader import LoadedPolicy
            from .tiger_policy import TigerPolicy
            loaded = LoadedPolicy(args.checkpoint, args.dataset, args.pv_csv, args.price_csv)
            if args.capacity != loaded.args.capacity_gpus:
                raise ValueError("Capacity mismatch with learned model")
            if not args.attach:
                raise ValueError("Learned policies require --attach to existing GPU Jobs, not the CPU demo")
            policy = TigerPolicy(loaded, args.policy, args.snapshot)
        client = Kubectl(args.context, args.namespace)
        if args.attach:
            if args.policy != "fifo":
                policy.running_start = client.running_start
            existing = client.list_jobs(run)
            if not existing:
                raise ValueError("No Jobs found for attached run")
            if args.policy != "fifo":
                for job in existing:
                    containers = job["spec"]["template"]["spec"]["containers"]
                    requested = sum(int(c.get("resources", {}).get("limits", {}).get("nvidia.com/gpu", 0)) for c in containers)
                    if requested != slots(job) or job["spec"].get("parallelism", 1) != 1 or job["spec"].get("completions", 1) != 1:
                        raise ValueError("Attached GPU Job resource request does not match annotated capacity")
            return dispatch(client, run, args.capacity, len(existing), args.timeout, policy=policy,
                            emit=lambda s: print(s, flush=True))
        if client.list_jobs(run):
            raise RuntimeError("Run ID already exists; choose a new ID.")
        if any(not terminal(j) for j in client.all_jobs()):
            raise RuntimeError("A previous demo has nonterminal Jobs; inspect it before starting.")
        client.create(docs)
        print(json.dumps({"event": "queued", "run": run, "jobs": len(docs),
                          "capacity": args.capacity, "mode": "kwok-virtual-gpu" if args.virtual_gpu else "logical-cpu-demo"}), flush=True)
        return dispatch(client, run, args.capacity, len(docs), args.timeout,
                        emit=lambda s: print(s, flush=True), policy=policy)
    except (ValueError, KeyError, OSError, RuntimeError, TimeoutError, subprocess.SubprocessError) as exc:
        p.exit(1, f"Error: {exc}\n{getattr(exc, 'stderr', '') or ''}\n")


if __name__ == "__main__":
    raise SystemExit(main())
