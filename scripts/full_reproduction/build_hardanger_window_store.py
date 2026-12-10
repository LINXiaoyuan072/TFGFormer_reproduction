"""Stage 2 content audit and reusable per-archive Hardanger window stores."""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hardanger_io import open_audited_zip

SENSOR_ORDER = [
    "H1 Vest", "H1 East", "H2 Vest", "H3 East", "H3 Vest", "H4 East",
    "H4 Vest", "H5 East", "H5 Vest", "H6 East", "H6 Vest", "H7 East",
    "H7 Vest", "H8 East", "H9 Vest", "H9 East",
]


def _matlab_char(dataset):
    values = np.asarray(dataset).reshape(-1, order="F")
    return "".join(chr(int(value)) for value in values if int(value))


def _h5_value(handle, reference):
    return handle[reference]


def _h5_strings(handle, dataset):
    result = []
    for reference in np.asarray(dataset).reshape(-1, order="F"):
        target = _h5_value(handle, reference)
        if target.dtype.kind == "O":
            result.extend(_h5_strings(handle, target))
        else:
            result.append(_matlab_char(target))
    return result


def load_recording_payload(payload):
    """Load either classic MAT or MATLAB 7.3/HDF5 into the fields we audit."""
    try:
        return loadmat(io.BytesIO(payload), simplify_cells=True)["recording"]
    except NotImplementedError:
        pass
    with h5py.File(io.BytesIO(payload), "r") as handle:
        group = handle["recording"]
        sensor_group = group["sensor"]
        sensors = []
        count = int(np.asarray(sensor_group["channel"]).size)
        for index in range(count):
            def reference(field):
                return np.asarray(sensor_group[field]).reshape(-1, order="F")[index]
            data = np.asarray(_h5_value(handle, reference("data")), dtype=np.float32).T
            sensors.append({
                "channel": int(np.asarray(_h5_value(handle, reference("channel"))).squeeze()),
                "sensor_name": _matlab_char(_h5_value(handle, reference("sensor_name"))),
                "component_names": _h5_strings(handle, _h5_value(handle, reference("component_names"))),
                "component_units": _h5_strings(handle, _h5_value(handle, reference("component_units"))),
                "data": data,
                "location": _matlab_char(_h5_value(handle, reference("location"))),
            })
        return {"samplerate": float(np.asarray(group["samplerate"]).squeeze()), "sensor": sensors}


def sensor_signal(recording):
    sensors = np.atleast_1d(recording["sensor"])
    deck = {str(item["sensor_name"]): item for item in sensors if int(item["channel"]) <= 16}
    if set(deck) != set(SENSOR_ORDER):
        raise ValueError(f"deck sensor mismatch: {sorted(deck)}")
    signals, mapping = [], []
    for model_channel, name in enumerate(SENSOR_ORDER, 1):
        item = deck[name]
        component_names = [str(x).lower() for x in np.atleast_1d(item["component_names"])]
        component = component_names.index("z")
        units = [str(x) for x in np.atleast_1d(item["component_units"])]
        data = np.asarray(item["data"], dtype=np.float32)
        signals.append(data[:, component])
        mapping.append({
            "model_channel_1based": model_channel,
            "logger_channel": int(item["channel"]), "sensor_name": name,
            "component": "z", "unit": units[component],
            "location": str(item["location"]),
        })
    return np.stack(signals), mapping


def dominant_frequency(signal, sample_rate=10.0):
    finite = np.where(np.isfinite(signal), signal, 0.0).astype(np.float64)
    trace = finite.mean(axis=0)
    trace -= trace.mean()
    if len(trace) < 2 or not np.any(trace):
        return None
    amplitude = np.abs(np.fft.rfft(trace))
    amplitude[0] = 0
    return float(np.fft.rfftfreq(len(trace), 1 / sample_rate)[int(amplitude.argmax())])


def create_store(path):
    handle = h5py.File(path, "w")
    handle.create_dataset(
        "windows", shape=(0, 16, 1024), maxshape=(None, 16, 1024),
        dtype="f4", chunks=(8, 16, 1024), compression="lzf", shuffle=True,
    )
    handle.create_dataset("record_index", shape=(0,), maxshape=(None,), dtype="i4", chunks=True)
    handle.create_dataset("start_sample", shape=(0,), maxshape=(None,), dtype="i4", chunks=True)
    return handle


def append_windows(store, values, record_index, starts):
    if not values:
        return
    values = np.stack(values).astype(np.float32, copy=False)
    old, new = len(store["windows"]), len(store["windows"]) + len(values)
    for name in ["windows", "record_index", "start_sample"]:
        store[name].resize((new,) + store[name].shape[1:])
    store["windows"][old:new] = values
    store["record_index"][old:new] = record_index
    store["start_sample"][old:new] = np.asarray(starts, dtype=np.int32)


def process_archive(raw_path, output_dir, force=False):
    stem = raw_path.stem
    final_h5 = output_dir / "window_store" / f"{stem}.h5"
    final_json = output_dir / "records" / f"{stem}.json"
    if final_h5.exists() and final_json.exists() and not force:
        return json.loads(final_json.read_text()), "skipped"
    part_h5 = final_h5.with_suffix(".h5.part")
    if part_h5.exists():
        part_h5.unlink()
    archive, repair = open_audited_zip(raw_path)
    records, excluded, mapping_reference = [], [], None
    started = time.monotonic()
    with archive, create_store(part_h5) as store:
        members = sorted(x.filename for x in archive.infolist() if x.filename.lower().endswith(".mat"))
        for record_index, member in enumerate(members):
            row = {"record_index": record_index, "recording": member}
            try:
                payload = archive.read(member)
                recording = load_recording_payload(payload)
                sample_rate = float(recording["samplerate"])
                if sample_rate != 10:
                    raise ValueError(f"samplerate={sample_rate}")
                signal, mapping = sensor_signal(recording)
                if mapping_reference is None:
                    mapping_reference = mapping
                elif mapping != mapping_reference:
                    raise ValueError("sensor mapping changed")
                finite = np.isfinite(signal)
                values = signal[finite].astype(np.float64)
                valid_windows, starts, nonfinite_windows = [], [], 0
                for start in range(867, signal.shape[1] - 1024 + 1, 1024):
                    window = signal[:, start:start + 1024]
                    if np.isfinite(window).all():
                        valid_windows.append(window.copy()); starts.append(start)
                    else:
                        nonfinite_windows += 1
                append_windows(store, valid_windows, record_index, starts)
                row.update(
                    status="accepted", sample_rate_hz=sample_rate,
                    samples=int(signal.shape[1]), payload_bytes=len(payload),
                    nonfinite_values=int((~finite).sum()),
                    accepted_windows=len(valid_windows), nonfinite_windows=nonfinite_windows,
                    rms_g=float(np.sqrt(np.mean(values ** 2))) if len(values) else None,
                    mean_abs_g=float(np.mean(np.abs(values))) if len(values) else None,
                    max_abs_g=float(np.max(np.abs(values))) if len(values) else None,
                    dominant_frequency_hz=dominant_frequency(signal, sample_rate),
                )
            except Exception as exc:
                row.update(status="excluded", error=f"{type(exc).__name__}: {exc}", accepted_windows=0)
                excluded.append(row)
            records.append(row)
            if (record_index + 1) % 25 == 0 or record_index + 1 == len(members):
                print(f"{raw_path.name}: {record_index + 1}/{len(members)} records, "
                      f"{len(store['windows'])} windows", flush=True)
                store.flush()
        store.attrs.update(
            archive=raw_path.name, trim_initial_samples=867, window_length=1024,
            stride=1024, sample_rate_hz=10, axis="z", unit="g",
        )
    os.replace(part_h5, final_h5)
    report = {
        "archive": raw_path.name, "zip_access": repair,
        "mat_records": len(records),
        "accepted_records": sum(x["status"] == "accepted" for x in records),
        "excluded_records": len(excluded),
        "accepted_windows": sum(x.get("accepted_windows", 0) for x in records),
        "sensor_mapping": mapping_reference, "records": records,
        "elapsed_seconds": time.monotonic() - started,
        "window_store": str(final_h5),
    }
    final_json.write_text(json.dumps(report, indent=2) + "\n")
    return report, "completed"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--audit", type=Path,
                        default=ROOT / "data/audits/hardanger_all_months")
    parser.add_argument("--archive", action="append", help="optional exact archive name")
    parser.add_argument("--force", action="store_true", help="atomically rebuild selected existing stores")
    args = parser.parse_args()
    for folder in [args.audit / "window_store", args.audit / "records"]:
        folder.mkdir(parents=True, exist_ok=True)
    inventory = json.loads((args.audit / "archive_inventory.json").read_text())
    usable = [x["archive"] for x in inventory["rows"] if x["status"] == "usable"]
    if args.archive:
        usable = [x for x in usable if x in set(args.archive)]
    summaries = []
    for index, name in enumerate(usable, 1):
        print(f"ARCHIVE {index}/{len(usable)} {name}", flush=True)
        report, status = process_archive(args.raw / name, args.audit, force=args.force)
        summaries.append({k: report[k] for k in [
            "archive", "mat_records", "accepted_records", "excluded_records",
            "accepted_windows", "elapsed_seconds", "window_store",
        ]})
        print(f"ARCHIVE_DONE {name} {status} windows={report['accepted_windows']}", flush=True)
    output = {
        "archive_count": len(summaries),
        "record_count": sum(x["mat_records"] for x in summaries),
        "accepted_record_count": sum(x["accepted_records"] for x in summaries),
        "excluded_record_count": sum(x["excluded_records"] for x in summaries),
        "window_count": sum(x["accepted_windows"] for x in summaries),
        "archives": summaries,
    }
    (args.audit / "window_store_summary.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
