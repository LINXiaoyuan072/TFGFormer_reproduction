"""Stage 2: inventory and integrity audit of every official MidFreq archive."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hardanger_io import open_audited_zip


def sha256_stream(path, block=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while data := source.read(block):
            digest.update(data)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/audits/hardanger_all_months")
    parser.add_argument("--rehash", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source_manifest = json.loads((args.raw / "hardanger_midfreq_download_manifest.json").read_text())
    prior_hashes = {x["name"]: x.get("sha256") for x in source_manifest["files"]}
    rows = []
    for index, item in enumerate(sorted(source_manifest["files"], key=lambda x: x["name"]), 1):
        path = args.raw / item["name"]
        row = {
            "archive": item["name"], "official_bytes": item["size"],
            "local_bytes": path.stat().st_size if path.exists() else None,
            "size_match": path.exists() and path.stat().st_size == item["size"],
            "sha256": sha256_stream(path) if args.rehash else prior_hashes[item["name"]],
            "source_identifier": item["identifier"], "license": item["license"],
        }
        try:
            archive, repair = open_audited_zip(path)
            with archive:
                members = archive.infolist()
                mats = [x for x in members if x.filename.lower().endswith(".mat")]
                row.update(status="usable", member_count=len(members), mat_count=len(mats),
                           uncompressed_bytes=sum(x.file_size for x in members), **repair)
        except Exception as exc:
            row.update(status="official_source_truncated_unrecoverable", member_count=None,
                       mat_count=None, uncompressed_bytes=None, mode="unusable",
                       virtual_suffix_bytes=0, error=f"{type(exc).__name__}: {exc}")
        rows.append(row)
        print(f"[{index:02d}/58] {row['archive']} {row['status']}", flush=True)
    fields = sorted({key for row in rows for key in row})
    with (args.output / "archive_inventory.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    summary = {
        "source_manifest": str(args.raw / "hardanger_midfreq_download_manifest.json"),
        "official_archive_count": len(rows),
        "usable_archive_count": sum(x["status"] == "usable" for x in rows),
        "virtual_repair_count": sum(x.get("mode") == "virtual_eocd_repair" for x in rows),
        "unusable_archive_count": sum(x["status"] != "usable" for x in rows),
        "usable_mat_members": sum(x.get("mat_count") or 0 for x in rows),
        "rows": rows,
    }
    (args.output / "archive_inventory.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
