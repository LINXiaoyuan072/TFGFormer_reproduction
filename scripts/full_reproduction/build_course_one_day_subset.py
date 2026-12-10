"""Build a deterministic, recording-diverse 4000/1000/2000 course subset."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict, deque
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/processed/hardanger_paper_random"
OUTPUT = ROOT / "data/processed/hardanger_course_one_day"
COUNTS = {"train": 4000, "val": 1000, "test": 2000}
SEED = 20261202


def select_diverse(rows: list[dict], count: int, seed: int) -> list[dict]:
    """Round-robin recordings so the small subset spans many events and months."""
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["recording"]].append(row)
    queues = []
    for values in groups.values():
        rng.shuffle(values)
        queues.append(deque(values))
    rng.shuffle(queues)
    selected = []
    active = queues
    while active and len(selected) < count:
        next_active = []
        for queue in active:
            if len(selected) >= count:
                break
            selected.append(queue.popleft())
            if queue:
                next_active.append(queue)
        rng.shuffle(next_active)
        active = next_active
    if len(selected) != count:
        raise RuntimeError(f"requested {count}, selected {len(selected)}")
    return selected


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    with (SOURCE / "split_manifest.csv").open(newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        rows = list(reader)
    selected = []
    selection_stats = {}
    for offset, (split, count) in enumerate(COUNTS.items()):
        candidates = [row for row in rows if row["split"] == split]
        chosen = select_diverse(candidates, count, SEED + offset)
        selected.extend(chosen)
        selection_stats[split] = {
            "windows": len(chosen),
            "months": len({row["month"] for row in chosen}),
            "recordings": len({row["recording"] for row in chosen}),
            "windows_by_month": dict(sorted(Counter(row["month"] for row in chosen).items())),
        }
    OUTPUT.mkdir(parents=True)
    with (OUTPUT / "split_manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader(); writer.writerows(selected)
    for name in ["masks.json", "preprocessing.json"]:
        if (SOURCE / name).exists():
            shutil.copy2(SOURCE / name, OUTPUT / name)
    manifest_bytes = (OUTPUT / "split_manifest.csv").read_bytes()
    manifest = {
        "name": OUTPUT.name,
        "purpose": "One-day course matrix; fixed recording-diverse subset of the paper-random protocol.",
        "source": str(SOURCE.relative_to(ROOT)),
        "selection_seed": SEED,
        "requested_counts": COUNTS,
        "selection_stats": selection_stats,
        "split_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "limitations": [
            "This is a compute-bounded course subset, not the authors' exact dataset.",
            "The source protocol is random by window, so recordings can still occur in multiple splits.",
        ],
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
