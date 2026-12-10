"""Monitor the two long-running course shards and render V1-V7 when complete."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results/course_reproduction/hardanger_full"
STATUS = ROOT / "results/course_reproduction/course_matrix_status.json"


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        with Path(f"/proc/{pid}/stat").open() as handle:
            return handle.read().split()[2] != "Z"
    except (OSError, FileNotFoundError, ProcessLookupError):
        return False


def inspect_runs() -> dict:
    states = {"completed": 0, "failed": 0, "running": 0}
    for path in RUNS.glob("*/*/seed_*/run.json"):
        try:
            state = json.loads(path.read_text()).get("status", "running")
        except (OSError, json.JSONDecodeError):
            state = "running"
        states[state if state in states else "running"] += 1
    states["expected"] = 24
    return states


def write_status(pids: list[int], phase: str, **extra):
    report = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "phase": phase,
        "shard_pids": pids,
        "shards_alive": [alive(pid) for pid in pids],
        "runs": inspect_runs(),
        **extra,
    }
    STATUS.write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pids", nargs=2, type=int)
    parser.add_argument("--poll-seconds", type=int, default=60)
    args = parser.parse_args()
    while any(alive(pid) for pid in args.pids):
        write_status(args.pids, "training")
        time.sleep(args.poll_seconds)
    states = inspect_runs()
    if states["completed"] == states["expected"] and not states["failed"]:
        command = [str(ROOT / ".venv310/bin/python"),
                   str(ROOT / "scripts/full_reproduction/plot_course_results.py")]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        write_status(args.pids, "completed" if result.returncode == 0 else "plot_failed",
                     plot_returncode=result.returncode, plot_stdout=result.stdout,
                     plot_stderr=result.stderr)
    else:
        write_status(args.pids, "training_failed_or_incomplete")


if __name__ == "__main__":
    main()
