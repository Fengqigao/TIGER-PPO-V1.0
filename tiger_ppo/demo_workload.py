"""Small, bounded CPU workload for validating a Kubernetes Job lifecycle."""
import argparse
import hashlib
import json
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=15)
    args = p.parse_args()
    if not 0 < args.seconds <= 3600:
        p.error("--seconds must be in (0, 3600]")
    start = time.monotonic()
    count = 0
    digest = b"TIGER-PPO demo"
    print(json.dumps({"event": "started", "mode": "cpu-demo"}), flush=True)
    while time.monotonic() - start < args.seconds:
        for _ in range(500):
            digest = hashlib.sha256(digest).digest()
            count += 1
        time.sleep(0.01)
    print(json.dumps({"event": "completed", "iterations": count,
                      "elapsed_seconds": round(time.monotonic() - start, 3)}), flush=True)


if __name__ == "__main__":
    main()
