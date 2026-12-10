"""Build leakage-audited stage-3 split manifests over the HDF5 window stores."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MASKS = {
    "S25": [2, 8, 11, 13],
    "S50": [2, 5, 7, 8, 9, 11, 13, 14],
    "S75": [1, 2, 4, 5, 7, 8, 9, 11, 12, 13, 14, 16],
}
FOUR_MONTHS = {"2014-02", "2014-08", "2014-09", "2014-10"}


def month_from_archive(name: str) -> str:
    match = re.fullmatch(r"MidFreq_(\d{4})_(\d{1,2})\.zip", name)
    return f"{match.group(1)}-{int(match.group(2)):02d}"


def inventory(audit: Path) -> list[dict]:
    rows = []
    for report_path in sorted((audit / "records").glob("MidFreq_*.json")):
        report = json.loads(report_path.read_text())
        archive = report["archive"]
        month = month_from_archive(archive)
        record_names = {x["record_index"]: x["recording"] for x in report["records"]}
        record_nonfinite = {x["record_index"]: int(x.get("nonfinite_values", 0)) > 0
                            for x in report["records"]}
        h5_path = audit / "window_store" / (Path(archive).stem + ".h5")
        if not h5_path.exists():
            raise FileNotFoundError(h5_path)
        with h5py.File(h5_path, "r") as handle:
            records = handle["record_index"][:]
            starts = handle["start_sample"][:]
        for index, (record_index, start) in enumerate(zip(records, starts)):
            identity = f"{archive}:{index}:{int(record_index)}:{int(start)}"
            rows.append({
                "window_id": hashlib.sha1(identity.encode()).hexdigest()[:16],
                "archive": archive, "month": month,
                "h5_path": str(h5_path.relative_to(ROOT)), "h5_index": index,
                "record_index": int(record_index), "recording": record_names[int(record_index)],
                "start_sample": int(start),
                "record_had_nonfinite": int(record_nonfinite[int(record_index)]),
            })
    ids = [x["window_id"] for x in rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Non-unique window IDs")
    return rows


def exact_random(rows: list[dict], seed: int) -> dict[str, str]:
    order = np.random.default_rng(seed).permutation(len(rows))
    shuffled = [rows[int(index)] for index in order]
    n = len(shuffled); n_train = int(.7 * n); n_val = int(.2 * n)
    return {row["window_id"]: ("train" if i < n_train else "val" if i < n_train + n_val else "test")
            for i, row in enumerate(shuffled)}


def grouped_split(rows: list[dict], group_key, seed: int) -> dict[str, str]:
    groups = defaultdict(list)
    for row in rows:
        groups[group_key(row)].append(row)
    items = list(groups.items())
    random.Random(seed).shuffle(items)
    total = len(rows); limits = {"train": .7 * total, "val": .2 * total, "test": .1 * total}
    assigned = Counter(); result = {}
    # Largest deficit in relative target units gives a deterministic balanced allocation.
    for _, members in sorted(items, key=lambda x: len(x[1]), reverse=True):
        split = max(limits, key=lambda s: (limits[s] - assigned[s]) / limits[s])
        for row in members:
            result[row["window_id"]] = split
        assigned[split] += len(members)
    return result


def chronological_month_split(rows: list[dict]) -> dict[str, str]:
    counts = Counter(row["month"] for row in rows)
    months = sorted(counts)
    total = len(rows); cumulative = 0; month_splits = {}
    for month in months:
        midpoint = cumulative + counts[month] / 2
        month_splits[month] = "train" if midpoint <= .7 * total else "val" if midpoint <= .9 * total else "test"
        cumulative += counts[month]
    if set(month_splits.values()) != {"train", "val", "test"}:
        raise RuntimeError(f"Unable to make three month splits: {month_splits}")
    return {row["window_id"]: month_splits[row["month"]] for row in rows}


def leakage(rows: list[dict]) -> dict:
    split_sets = {split: {x["window_id"] for x in rows if x["split"] == split}
                  for split in ["train", "val", "test"]}
    record_sets = {split: {(x["archive"], x["record_index"]) for x in rows if x["split"] == split}
                   for split in split_sets}
    month_sets = {split: {x["month"] for x in rows if x["split"] == split} for split in split_sets}
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    return {
        "window_overlap": {f"{a}_{b}": len(split_sets[a] & split_sets[b]) for a, b in pairs},
        "record_overlap": {f"{a}_{b}": len(record_sets[a] & record_sets[b]) for a, b in pairs},
        "month_overlap": {f"{a}_{b}": len(month_sets[a] & month_sets[b]) for a, b in pairs},
    }


def write_protocol(root: Path, name: str, rows: list[dict], assignments: dict[str, str], seed: int,
                   description: str) -> None:
    output = root / name
    output.mkdir(parents=True, exist_ok=True)
    selected = [dict(row, split=assignments[row["window_id"]]) for row in rows if row["window_id"] in assignments]
    selected.sort(key=lambda x: (x["split"], x["month"], x["archive"], x["h5_index"]))
    with (output / "split_manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selected[0]))
        writer.writeheader(); writer.writerows(selected)
    split_counts = Counter(row["split"] for row in selected)
    manifest = {
        "name": name, "description": description, "seed": seed,
        "window_count": len(selected), "split_counts": dict(split_counts),
        "archive_count": len({x["archive"] for x in selected}),
        "month_count": len({x["month"] for x in selected}),
        "leakage_audit": leakage(selected),
        "source_audit": str(ROOT / "data/audits/hardanger_all_months"),
        "split_manifest_sha256": hashlib.sha256((output / "split_manifest.csv").read_bytes()).hexdigest(),
        "paper_reproduction_caveat": (
            "The paper does not publish its exact month list or split seed. This protocol is auditable "
            "but cannot be asserted to be the authors' exact sample set."),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    preprocessing = {
        "dataset": "Hardanger Bridge official MidFreq", "channels": 16, "axis": "Z",
        "sample_rate_hz": 10, "trim_initial_samples_per_record": 867,
        "window_length": 1024, "stride": 1024, "extra_filtering": "none",
        "normalization": "none", "nonfinite_policy": "drop affected window",
    }
    (output / "preprocessing.json").write_text(json.dumps(preprocessing, indent=2) + "\n")
    masks = {scenario: {"missing_channels_1based": channels,
                        "observed_channels_1based": [i for i in range(1, 17) if i not in channels]}
             for scenario, channels in MASKS.items()}
    (output / "masks.json").write_text(json.dumps(masks, indent=2) + "\n")
    print(name, json.dumps(manifest, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path,
                        default=ROOT / "data/audits/hardanger_all_months")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    audit_summary = json.loads((args.audit / "content_audit_summary.json").read_text())
    if audit_summary["completion"] != "complete":
        raise RuntimeError("Content audit is not complete; do not freeze partial stage-3 manifests")
    rows = inventory(args.audit)
    write_protocol(args.output, "hardanger_paper_random", rows, exact_random(rows, args.seed), args.seed,
                   "All valid windows; random 7:2:1 split matching the paper's stated split type.")
    write_protocol(args.output, "hardanger_record_holdout", rows,
                   grouped_split(rows, lambda x: (x["archive"], x["record_index"]), args.seed), args.seed,
                   "Whole recording files assigned to one split; diagnoses within-record leakage.")
    write_protocol(args.output, "hardanger_month_holdout", rows, chronological_month_split(rows), args.seed,
                   "Chronological whole-month holdout; diagnoses out-of-month generalization.")
    # Match the peer's documented 629-window protocol: any recording containing
    # a nonfinite value is excluded in full, even when some of its windows are finite.
    four = [row for row in rows if row["month"] in FOUR_MONTHS and not row["record_had_nonfinite"]]
    write_protocol(args.output, "hardanger_four_month_replication", four, exact_random(four, args.seed), args.seed,
                   "Peer-comparable subset: 2014-02, 2014-08, 2014-09 and 2014-10.")


if __name__ == "__main__":
    main()
