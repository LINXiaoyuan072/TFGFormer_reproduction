"""Aggregate stage-2 record audits and render the full-library audit figure."""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def archive_month(name: str) -> str:
    match = re.fullmatch(r"MidFreq_(\d{4})_(\d{1,2})\.zip", name)
    if not match:
        raise ValueError(name)
    return f"{match.group(1)}-{int(match.group(2)):02d}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path,
                        default=ROOT / "data/audits/hardanger_all_months")
    parser.add_argument("--report", type=Path,
                        default=ROOT / "reports/full_reproduction/phase2_hardanger_audit.png")
    args = parser.parse_args()
    inventory = json.loads((args.audit / "archive_inventory.json").read_text())
    reports = []
    for path in sorted((args.audit / "records").glob("MidFreq_*.json")):
        reports.append(json.loads(path.read_text()))
    if not reports:
        raise RuntimeError("No record reports found; run build_hardanger_window_store.py first")

    rows = []
    mappings = {}
    for report in reports:
        month = archive_month(report["archive"])
        for item in report["records"]:
            row = {
                "archive": report["archive"], "month": month,
                "record_index": item["record_index"], "recording": item["recording"],
                "status": item["status"], "error": item.get("error", ""),
                "sample_rate_hz": item.get("sample_rate_hz"),
                "samples": item.get("samples"), "payload_bytes": item.get("payload_bytes"),
                "nonfinite_values": item.get("nonfinite_values"),
                "accepted_windows": item.get("accepted_windows", 0),
                "nonfinite_windows": item.get("nonfinite_windows"),
                "rms_g": item.get("rms_g"), "mean_abs_g": item.get("mean_abs_g"),
                "max_abs_g": item.get("max_abs_g"),
                "dominant_frequency_hz": item.get("dominant_frequency_hz"),
            }
            rows.append(row)
        for mapping in report.get("sensor_mapping") or []:
            mappings[mapping["model_channel_1based"]] = mapping

    fields = list(rows[0])
    with (args.audit / "record_inventory.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    mapping_fields = ["model_channel_1based", "logger_channel", "sensor_name", "component", "unit", "location"]
    with (args.audit / "channel_mapping.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=mapping_fields)
        writer.writeheader(); writer.writerows([mappings[key] for key in sorted(mappings)])

    numeric_fields = ["samples", "nonfinite_values", "accepted_windows", "rms_g",
                      "mean_abs_g", "max_abs_g", "dominant_frequency_hz"]
    stats = []
    for month in sorted({row["month"] for row in rows}):
        selected = [row for row in rows if row["month"] == month]
        entry = {"month": month, "records": len(selected),
                 "accepted_records": sum(row["status"] == "accepted" for row in selected)}
        for field in numeric_fields:
            values = np.asarray([row[field] for row in selected if row[field] is not None], dtype=float)
            entry[field + "_mean"] = float(values.mean()) if len(values) else None
            entry[field + "_median"] = float(np.median(values)) if len(values) else None
            entry[field + "_max"] = float(values.max()) if len(values) else None
        entry["accepted_windows_sum"] = sum(row["accepted_windows"] for row in selected)
        stats.append(entry)
    with (args.audit / "rms_spectrum_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(stats[0]))
        writer.writeheader(); writer.writerows(stats)

    usable_archives = [x for x in inventory["rows"] if x["status"] == "usable"]
    failed_archives = [x for x in inventory["rows"] if x["status"] != "usable"]
    accepted = [row for row in rows if row["status"] == "accepted"]
    summary = {
        "official_archive_count": len(inventory["rows"]),
        "usable_archive_count": len(usable_archives),
        "content_audited_archive_count": len(reports),
        "official_truncated_archives": [x["archive"] for x in failed_archives],
        "record_count": len(rows),
        "accepted_record_count": len(accepted),
        "excluded_record_count": len(rows) - len(accepted),
        "accepted_window_count": sum(row["accepted_windows"] for row in accepted),
        "records_with_nonfinite_values": sum((row["nonfinite_values"] or 0) > 0 for row in accepted),
        "preprocessing": {"sample_rate_hz": 10, "axis": "Z", "trim_initial_samples": 867,
                          "window_length": 1024, "stride": 1024, "normalization": "none"},
        "completion": "complete" if len(reports) == len(usable_archives) else "partial",
    }
    (args.audit / "content_audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    labels = [x["month"] for x in stats]
    counts = np.asarray([x["records"] for x in stats])
    windows = np.asarray([x["accepted_windows_sum"] for x in stats])
    rms = np.asarray([x["rms_g_median"] or np.nan for x in stats])
    peak = np.asarray([x["max_abs_g_median"] or np.nan for x in stats])
    dom = np.asarray([x["dominant_frequency_hz_median"] or np.nan for x in stats])
    x = np.arange(len(labels))
    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    axes[0, 0].bar(x, counts, label="MAT records", alpha=.75)
    axes[0, 0].bar(x, windows, label="1024-point windows", alpha=.65)
    axes[0, 0].set(ylabel="Count", title="Hardanger archive coverage")
    axes[0, 0].legend()
    axes[0, 1].plot(x, rms, "o-", ms=3, label="Median RMS")
    axes[0, 1].plot(x, peak, "o-", ms=3, label="Median peak |a|")
    axes[0, 1].set(ylabel="Acceleration (g)", yscale="log", title="Signal amplitude by month")
    axes[0, 1].legend()
    axes[1, 0].plot(x, dom, "o-", ms=3, color="tab:green")
    axes[1, 0].set(ylabel="Frequency (Hz)", title="Median dominant frequency")
    sample_counts = np.asarray([row["samples"] for row in accepted if row["samples"] is not None])
    axes[1, 1].hist(sample_counts, bins=min(50, max(5, int(np.sqrt(len(sample_counts))))), color="tab:purple", alpha=.75)
    axes[1, 1].set(xlabel="Samples per record", ylabel="Records", title="Record-length distribution")
    for axis in [axes[0, 0], axes[0, 1], axes[1, 0]]:
        axis.set_xticks(x[::max(1, len(x) // 12)], labels[::max(1, len(x) // 12)], rotation=45, ha="right")
        axis.grid(alpha=.2)
    axes[1, 1].grid(alpha=.2)
    fig.suptitle(f"Hardanger MidFreq audit: {len(reports)}/{len(usable_archives)} usable archives processed; "
                 f"{summary['accepted_window_count']:,} valid windows")
    fig.tight_layout()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.report, dpi=180)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
