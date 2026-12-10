"""Run a sharded, predeclared stage-5 ablation and stability matrix on S50."""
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
    architecture = [
        ("full", {}), ("without_frequency_loss", {"--frequency-weight": "0"}),
        ("without_fm", {"--variant": "without_fm"}),
        ("without_gm", {"--variant": "without_gm"}),
        ("without_msdf", {"--variant": "without_msdf"}),
        ("channel_last_gate", {"--gate-layout": "channel"}),
        ("windowed_fm16", {"--variant": "windowed_fm16"}),
    ]
    jobs = [(name, seed, overrides) for name, overrides in architecture for seed in range(5)]
    # Stability sensitivity is a seed-0 diagnostic screen selected only by validation loss.
    for lr in [0.001, 0.003, 0.01]:
        jobs.append((f"stability_lr_{lr:g}", 0, {"--learning-rate": str(lr)}))
    for weight in [0, 0.25, 0.5, 1]:
        jobs.append((f"stability_freq_{weight:g}", 0, {"--frequency-weight": str(weight)}))
    for clip in [0.5, 1, 5]:
        jobs.append((f"stability_clip_{clip:g}", 0, {"--clip-grad": str(clip)}))
    jobs = [job for index, job in enumerate(jobs) if index % args.shards == args.shard]
    failures = []
    for index, (name, seed, overrides) in enumerate(jobs, 1):
        output = ROOT / "results/full_reproduction/hardanger" / args.data.name / "ablations/S50" / name / f"seed_{seed}"
        if (output / "run.json").exists() and json.loads((output / "run.json").read_text()).get("status") == "completed":
            continue
        if output.exists():
            output = output.with_name(output.name + "_retry")
        command = [str(args.python), str(ROOT / "scripts/full_reproduction/train_hardanger_full.py"),
                   "--data", str(args.data), "--protocol",
                   str(ROOT / "configs/protocols/paper_text_strict.json"),
                   "--scenario", "S50", "--seed", str(seed), "--output", str(output),
                   "--device", f"cuda:{args.gpu}"]
        for key, value in overrides.items():
            command.extend([key, value])
        print(f"ABLATION_JOB {index}/{len(jobs)} {name} seed={seed}", flush=True)
        result = subprocess.run(command)
        if result.returncode:
            failures.append({"name": name, "seed": seed, "returncode": result.returncode})
    print(json.dumps({"shard": args.shard, "failures": failures}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
