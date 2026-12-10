"""Run one deterministic shard of the 30-run Hardanger dual-protocol matrix."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def completed(path: Path) -> bool:
    if not (path / "run.json").exists():
        return False
    return json.loads((path / "run.json").read_text()).get("status") == "completed"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, default=2)
    parser.add_argument("--python", type=Path, default=ROOT / ".venv310/bin/python")
    parser.add_argument("--data", type=Path,
                        default=ROOT / "data/processed/hardanger_paper_random")
    args = parser.parse_args()
    jobs = []
    for protocol in ["released_code_exact", "paper_text_strict"]:
        for scenario in ["S25", "S50", "S75"]:
            for seed in range(5):
                jobs.append((protocol, scenario, seed))
    jobs = [job for index, job in enumerate(jobs) if index % args.shards == args.shard]
    failures = []
    for index, (protocol, scenario, seed) in enumerate(jobs, 1):
        output = (ROOT / "results/full_reproduction/hardanger" / args.data.name / protocol / scenario /
                  f"seed_{seed}")
        print(f"MATRIX_JOB {index}/{len(jobs)} {protocol} {scenario} seed={seed}", flush=True)
        if completed(output):
            print("MATRIX_SKIP completed", output, flush=True)
            continue
        if output.exists():
            failed = output.with_name(output.name + "_incomplete")
            suffix = 1
            while failed.exists():
                suffix += 1; failed = output.with_name(output.name + f"_incomplete_{suffix}")
            output.rename(failed)
        command = [str(args.python), str(ROOT / "scripts/full_reproduction/train_hardanger_full.py"),
                   "--data", str(args.data),
                   "--protocol", str(ROOT / "configs/protocols" / f"{protocol}.json"),
                   "--scenario", scenario, "--seed", str(seed), "--output", str(output),
                   "--device", f"cuda:{args.gpu}"]
        result = subprocess.run(command)
        if result.returncode:
            failures.append({"protocol": protocol, "scenario": scenario, "seed": seed,
                             "returncode": result.returncode})
            print("MATRIX_FAILED", failures[-1], flush=True)
    print(json.dumps({"shard": args.shard, "jobs": len(jobs), "failures": failures}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
