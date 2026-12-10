"""Compute exact stage-3 signal statistics once and attach them to every manifest."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROTOCOLS = ["hardanger_paper_random", "hardanger_record_holdout",
             "hardanger_month_holdout", "hardanger_four_month_replication"]


def read_rows(folder):
    with (folder / "split_manifest.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    folders = [ROOT / "data/processed" / name for name in PROTOCOLS]
    manifests = {folder.name: read_rows(folder) for folder in folders}
    keys = {(row["h5_path"], int(row["h5_index"]))
            for rows in manifests.values() for row in rows}
    by_file = defaultdict(list)
    for path, index in keys: by_file[path].append(index)
    window_stats = {}
    for file_number, (relative, indices) in enumerate(sorted(by_file.items()), 1):
        print(f"STATS_FILE {file_number}/{len(by_file)} {relative}", flush=True)
        with h5py.File(ROOT / relative, "r") as handle:
            data = handle["windows"]
            for index in sorted(indices):
                value = data[index].astype(np.float64)
                window_stats[(relative, index)] = (float(np.sum(value**2)), float(np.sum(np.abs(value))),
                                                   float(np.max(np.abs(value))), value.size)
    for folder in folders:
        rows = manifests[folder.name]
        report = {"window_count": len(rows), "splits": {}}
        for split in ["train", "val", "test"]:
            selected = [window_stats[(row["h5_path"], int(row["h5_index"]))]
                        for row in rows if row["split"] == split]
            squares = sum(x[0] for x in selected); absolute = sum(x[1] for x in selected)
            elements = sum(x[3] for x in selected)
            report["splits"][split] = {
                "windows": len(selected), "elements": elements,
                "RMS_g": float(np.sqrt(squares/elements)), "mean_abs_g": absolute/elements,
                "max_abs_g": max(x[2] for x in selected),
            }
        (folder / "dataset_statistics.json").write_text(json.dumps(report, indent=2) + "\n")
        print(folder.name, json.dumps(report))


if __name__ == "__main__": main()
