"""Monitor the one retained full-data, 200-epoch TFGFormer course run."""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATUS = ROOT / "results/course_reproduction/single_run_status.json"


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except (OSError, FileNotFoundError, ProcessLookupError):
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pid", type=int)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--poll-seconds", type=int, default=60)
    args = parser.parse_args()
    while True:
        running = alive(args.pid)
        run_file = args.run_dir / "run.json"
        run = json.loads(run_file.read_text()) if run_file.exists() else {}
        history_file = args.run_dir / "history.json"
        history = json.loads(history_file.read_text()) if history_file.exists() else []
        report = {
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "phase": "training" if running else run.get("status", "process_ended"),
            "training_pid": args.pid,
            "process_alive": running,
            "scenario": run.get("arguments", {}).get("scenario"),
            "seed": run.get("arguments", {}).get("seed"),
            "epochs_target": run.get("resolved", {}).get("epochs"),
            "epochs_completed": len(history),
            "latest_epoch": history[-1] if history else None,
            "run_dir": str(args.run_dir),
        }
        STATUS.write_text(json.dumps(report, indent=2) + "\n")
        if not running:
            break
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
