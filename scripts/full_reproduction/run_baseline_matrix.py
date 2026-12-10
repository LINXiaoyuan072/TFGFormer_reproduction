"""Run one shard of the 5-baseline x 3-scenario x 5-seed fair matrix."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, default=2)
    parser.add_argument("--python", type=Path, default=ROOT / ".venv310/bin/python")
    parser.add_argument("--data", type=Path,
                        default=ROOT / "data/processed/hardanger_paper_random")
    args = parser.parse_args()
    jobs = [(model, scenario, seed) for model in ["DenseNet", "DFCN", "SwinIR", "DilateFormer", "PMTC"]
            for scenario in ["S25", "S50", "S75"] for seed in range(5)]
    jobs = [job for index, job in enumerate(jobs) if index % args.shards == args.shard]
    failures = []
    for index, (model, scenario, seed) in enumerate(jobs, 1):
        output = ROOT / "results/full_reproduction/hardanger" / args.data.name / "baselines" / model / scenario / f"seed_{seed}"
        if (output / "run.json").exists() and json.loads((output / "run.json").read_text()).get("status") == "completed":
            continue
        if output.exists():
            output = output.with_name(output.name + "_retry")
        command = [str(args.python), str(ROOT / "scripts/full_reproduction/train_hardanger_full.py"),
                   "--data", str(args.data), "--protocol", str(ROOT / "configs/protocols/paper_text_strict.json"),
                   "--scenario", scenario, "--seed", str(seed), "--output", str(output),
                   "--device", f"cuda:{args.gpu}", "--model", model]
        print(f"BASELINE_JOB {index}/{len(jobs)} {model} {scenario} seed={seed}", flush=True)
        result = subprocess.run(command)
        if result.returncode:
            failures.append({"model": model, "scenario": scenario, "seed": seed, "returncode": result.returncode})
    print(json.dumps({"shard": args.shard, "failures": failures}, indent=2))
    if failures: raise SystemExit(1)


if __name__ == "__main__":
    main()
