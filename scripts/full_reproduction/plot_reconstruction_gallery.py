"""Create auditable multi-case waveform and spectrum reconstruction galleries."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results/course_one_day_20261202"
OUT = ROOT / "reports/course_one_day_20261202"
OUT.mkdir(parents=True, exist_ok=True)
COLORS = {"truth": "#111111", "TFGFormer": "#e76f51", "DilateFormer": "#457b9d"}
QUANTILES = [.10, .25, .40, .60, .75, .90]
# Six fixed, well-spaced sensors from the twelve S75 missing channels.
SENSORS_1BASED = [1, 4, 7, 9, 12, 16]


def load_seed_zero(model: str) -> dict[str, np.ndarray]:
    path = RUNS / model / "S75" / "seed_0" / "test_predictions.npz"
    with np.load(path) as archive:
        return {key: archive[key] for key in ("target", "prediction", "observed", "window_id")}


def amplitude(signal: np.ndarray) -> np.ndarray:
    result = np.abs(np.fft.rfft(signal - signal.mean())) / signal.size
    result[1:-1] *= 2
    return result


def choose_cases(tfg: dict[str, np.ndarray]) -> list[dict]:
    target = tfg["target"]
    prediction = tfg["prediction"]
    observed = tfg["observed"]
    missing = np.flatnonzero(~observed[0, 0, :, 0])
    sample_rmse = np.sqrt(np.mean(
        (prediction[:, 0, missing] - target[:, 0, missing]) ** 2,
        axis=(1, 2),
    ))
    order = np.argsort(sample_rmse)
    cases = []
    for quantile, sensor in zip(QUANTILES, SENSORS_1BASED):
        sample = int(order[round(quantile * (len(order) - 1))])
        cases.append({
            "difficulty_quantile": quantile,
            "sample_index": sample,
            "window_id": str(tfg["window_id"][sample]),
            "sensor_1based": sensor,
            "all_missing_channel_TFGFormer_RMSE": float(sample_rmse[sample]),
        })
    return cases


def enrich_cases(cases: list[dict], target: np.ndarray,
                 tfg_prediction: np.ndarray, dilate_prediction: np.ndarray) -> None:
    frequency = np.fft.rfftfreq(1024, .1)
    band = frequency <= 4
    for case in cases:
        sample = case["sample_index"]
        channel = case["sensor_1based"] - 1
        truth = target[sample, 0, channel]
        predictions = {
            "TFGFormer": tfg_prediction[sample, 0, channel],
            "DilateFormer": dilate_prediction[sample, 0, channel],
        }
        target_amplitude = amplitude(truth)[band]
        denominator = np.linalg.norm(target_amplitude)
        for model, prediction in predictions.items():
            case[f"{model}_RMSE_g"] = float(np.sqrt(np.mean((prediction - truth) ** 2)))
            case[f"{model}_0_4Hz_spectrum_relative_error"] = float(
                np.linalg.norm(amplitude(prediction)[band] - target_amplitude) / denominator
            ) if denominator else None


def waveform_gallery(cases: list[dict], target: np.ndarray,
                     tfg_prediction: np.ndarray, dilate_prediction: np.ndarray) -> None:
    time = np.arange(1024) / 10
    fig, axes = plt.subplots(2, 3, figsize=(18, 9.5), sharex=True)
    for axis, case in zip(axes.flat, cases):
        sample = case["sample_index"]
        channel = case["sensor_1based"] - 1
        axis.plot(time, target[sample, 0, channel], color=COLORS["truth"], lw=1.25, label="Measured")
        axis.plot(time, tfg_prediction[sample, 0, channel], color=COLORS["TFGFormer"], lw=.9,
                  label="TFGFormer (MSDF)")
        axis.plot(time, dilate_prediction[sample, 0, channel], color=COLORS["DilateFormer"], lw=.9,
                  alpha=.9, label="DilateFormer")
        axis.set_title(
            f"q={100*case['difficulty_quantile']:.0f}% · sample {sample} · sensor {channel+1:02d}\n"
            f"RMSE: TFG={case['TFGFormer_RMSE_g']:.4g}, Dilate={case['DilateFormer_RMSE_g']:.4g}",
            fontsize=11,
        )
        axis.grid(alpha=.2)
        axis.set_xlabel("Time (s)")
        axis.set_ylabel("Acceleration (g)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(.5, .985))
    fig.suptitle("V11  S75 multi-case time-domain reconstruction · seed 0", fontsize=18, y=1.015)
    fig.tight_layout(rect=(0, 0, 1, .94))
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"V11_multi_waveform_gallery.{suffix}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def spectrum_gallery(cases: list[dict], target: np.ndarray,
                     tfg_prediction: np.ndarray, dilate_prediction: np.ndarray) -> None:
    frequency = np.fft.rfftfreq(1024, .1)
    fig, axes = plt.subplots(2, 3, figsize=(18, 9.5), sharex=True)
    for axis, case in zip(axes.flat, cases):
        sample = case["sample_index"]
        channel = case["sensor_1based"] - 1
        axis.plot(frequency, amplitude(target[sample, 0, channel]), color=COLORS["truth"], lw=1.25,
                  label="Measured")
        axis.plot(frequency, amplitude(tfg_prediction[sample, 0, channel]), color=COLORS["TFGFormer"], lw=.9,
                  label="TFGFormer (MSDF)")
        axis.plot(frequency, amplitude(dilate_prediction[sample, 0, channel]), color=COLORS["DilateFormer"],
                  lw=.9, alpha=.9, label="DilateFormer")
        axis.axvspan(0, 4, color="#adb5bd", alpha=.08)
        axis.set_xlim(0, 5)
        axis.set_title(
            f"q={100*case['difficulty_quantile']:.0f}% · sample {sample} · sensor {channel+1:02d}\n"
            f"0–4 Hz error: TFG={case['TFGFormer_0_4Hz_spectrum_relative_error']:.3f}, "
            f"Dilate={case['DilateFormer_0_4Hz_spectrum_relative_error']:.3f}",
            fontsize=11,
        )
        axis.grid(alpha=.2)
        axis.set_xlabel("Frequency (Hz)")
        axis.set_ylabel("Single-sided amplitude (g)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(.5, .985))
    fig.suptitle("V12  S75 multi-case spectrum reconstruction · seed 0", fontsize=18, y=1.015)
    fig.tight_layout(rect=(0, 0, 1, .94))
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"V12_multi_spectrum_gallery.{suffix}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    tfg = load_seed_zero("TFGFormer")
    dilate = load_seed_zero("DilateFormer")
    if not np.array_equal(tfg["window_id"], dilate["window_id"]):
        raise ValueError("TFGFormer and DilateFormer test window order differs")
    if not np.array_equal(tfg["target"], dilate["target"]):
        raise ValueError("TFGFormer and DilateFormer test targets differ")
    missing = set(np.flatnonzero(~tfg["observed"][0, 0, :, 0]) + 1)
    if not set(SENSORS_1BASED).issubset(missing):
        raise ValueError("A selected gallery sensor is not missing under S75")
    cases = choose_cases(tfg)
    enrich_cases(cases, tfg["target"], tfg["prediction"], dilate["prediction"])
    with (OUT / "reconstruction_gallery_cases.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    waveform_gallery(cases, tfg["target"], tfg["prediction"], dilate["prediction"])
    spectrum_gallery(cases, tfg["target"], tfg["prediction"], dilate["prediction"])
    print(OUT / "V11_multi_waveform_gallery.png")
    print(OUT / "V12_multi_spectrum_gallery.png")


if __name__ == "__main__":
    main()
