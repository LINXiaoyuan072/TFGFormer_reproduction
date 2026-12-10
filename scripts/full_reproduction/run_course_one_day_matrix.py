"""Run one of two shards of the 24-run one-day course matrix."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TRAINER = ROOT / "scripts/full_reproduction/train_hardanger_full.py"
PROTOCOL = ROOT / "configs/protocols/course_one_day.json"
DATA = ROOT / "data/processed/hardanger_course_one_day"
RESULTS = ROOT / "results/course_one_day_20261202"


def gpu_memory_used(gpu: int) -> int:
    result = subprocess.run(
        ["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True,
    )
    return int(result.stdout.strip().splitlines()[0])


def wait_for_gpu(gpu: int, threshold_mib: int) -> None:
    consecutive = 0
    while consecutive < 3:
        used = gpu_memory_used(gpu)
        print(f"GPU_WAIT gpu={gpu} used_mib={used} threshold_mib={threshold_mib}", flush=True)
        consecutive = consecutive + 1 if used <= threshold_mib else 0
        if consecutive < 3:
            time.sleep(30)


def completed(path: Path) -> bool:
    try:
        return json.loads((path / "run.json").read_text()).get("status") == "completed"
    except FileNotFoundError:
        return False


def jobs() -> list[dict]:
    result = []
    for model in ["TFGFormer", "DilateFormer"]:
        for scenario in ["S25", "S50", "S75"]:
            for seed in [0, 1, 2]:
                result.append({"label": model, "model": model, "variant": "full",
                               "scenario": scenario, "seed": seed})
    for variant in ["standard_mha", "without_msdf"]:
        for seed in [0, 1, 2]:
            result.append({"label": variant, "model": "TFGFormer", "variant": variant,
                           "scenario": "S75", "seed": seed})
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--shard", type=int, required=True, choices=[0, 1])
    parser.add_argument("--wait-for-free", action="store_true")
    parser.add_argument("--free-threshold-mib", type=int, default=2000)
    parser.add_argument("--python", type=Path, default=ROOT / ".venv310/bin/python")
    args = parser.parse_args()
    if args.wait_for_free:
        wait_for_gpu(args.gpu, args.free_threshold_mib)
    assigned = [job for index, job in enumerate(jobs()) if index % 2 == args.shard]
    failures = []
    for index, job in enumerate(assigned, 1):
        output = RESULTS / job["label"] / job["scenario"] / f"seed_{job['seed']}"
        print(f"COURSE_JOB {index}/{len(assigned)} {job}", flush=True)
        if completed(output):
            print(f"COURSE_SKIP {output}", flush=True)
            continue
        resume_from = None
        resume_epoch = None
        if output.exists():
            run_path = output / "run.json"
            last_path = output / "last.pt"
            if run_path.exists() and last_path.exists():
                previous_run = json.loads(run_path.read_text())
                resume_epoch = previous_run.get("last_epoch")
            suffix = 1
            archived = output.with_name(output.name + "_incomplete")
            while archived.exists():
                suffix += 1
                archived = output.with_name(output.name + f"_incomplete_{suffix}")
            output.rename(archived)
            if resume_epoch is not None:
                resume_from = archived / "last.pt"
                print(f"COURSE_RESUME epoch={resume_epoch} checkpoint={resume_from}", flush=True)
        command = [
            str(args.python), str(TRAINER), "--data", str(DATA), "--protocol", str(PROTOCOL),
            "--scenario", job["scenario"], "--seed", str(job["seed"]),
            "--output", str(output), "--device", f"cuda:{args.gpu}",
            "--model", job["model"], "--variant", job["variant"],
        ]
        if resume_from is not None:
            command.extend(["--resume-from", str(resume_from), "--start-epoch", str(resume_epoch)])
        process = subprocess.run(command, cwd=ROOT)
        if process.returncode:
            failure = {**job, "returncode": process.returncode}
            failures.append(failure)
            print(f"COURSE_FAILED {failure}", flush=True)
    summary = {"gpu": args.gpu, "shard": args.shard, "jobs": len(assigned), "failures": failures}
    (RESULTS / f"shard_{args.shard}_summary.json").parent.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"shard_{args.shard}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
