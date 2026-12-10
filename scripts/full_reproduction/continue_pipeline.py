"""Persistent two-GPU phase 4-6 scheduler started after the current main shards."""
from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON = ROOT / ".venv310/bin/python"
LOGS = ROOT / "logs/full_reproduction"
STATUS = ROOT / "results/full_reproduction/pipeline_status.json"
INITIAL_PIDS = [58803, 58805]


def alive(pid):
    try: os.kill(pid, 0); return True
    except ProcessLookupError: return False


def write_status(stage, state, **details):
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    payload = {"stage": stage, "state": state, "updated_utc": datetime.now(timezone.utc).isoformat(), **details}
    STATUS.write_text(json.dumps(payload, indent=2) + "\n")


def run_pair(stage, script, data):
    write_status(stage, "running", dataset=data)
    processes, handles = [], []
    for gpu in [0, 1]:
        log = LOGS / f"{stage}_gpu{gpu}.log"
        handle = log.open("a"); handles.append(handle)
        command = [str(PYTHON), str(ROOT / "scripts/full_reproduction" / script),
                   "--gpu", str(gpu), "--shard", str(gpu), "--data", str(ROOT / "data/processed" / data)]
        processes.append(subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT))
    codes = [process.wait() for process in processes]
    for handle in handles: handle.close()
    write_status(stage, "finished", dataset=data, returncodes=codes)
    return codes


def aggregate(data):
    root = ROOT / "results/full_reproduction/hardanger" / data
    subprocess.run([str(PYTHON), str(ROOT / "scripts/full_reproduction/aggregate_and_compare.py"),
                    "--root", str(root), "--output", str(ROOT / "reports/full_reproduction" / data)], cwd=ROOT)


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    write_status("four_month_main", "waiting_for_existing_shards", pids=INITIAL_PIDS)
    while any(alive(pid) for pid in INITIAL_PIDS): time.sleep(30)
    aggregate("hardanger_four_month_replication")
    stages = [
        ("four_month_ablation", "run_ablation_matrix.py", "hardanger_four_month_replication"),
        ("four_month_baselines", "run_baseline_matrix.py", "hardanger_four_month_replication"),
        ("full_library_main", "run_main_matrix.py", "hardanger_paper_random"),
        ("full_library_ablation", "run_ablation_matrix.py", "hardanger_paper_random"),
        ("full_library_baselines", "run_baseline_matrix.py", "hardanger_paper_random"),
    ]
    previous_data = None
    for stage, script, data in stages:
        if previous_data and data != previous_data: aggregate(previous_data)
        run_pair(stage, script, data); previous_data = data
    aggregate(previous_data)
    write_status("all", "finished")


if __name__ == "__main__": main()
