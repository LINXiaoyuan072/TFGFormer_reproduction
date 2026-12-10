"""Plot four reconstruction models separately against measurement in a matrix."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results/course_one_day_20261202"
OUT = ROOT / "reports/course_one_day_20261202"
CASE_FILE = OUT / "reconstruction_gallery_cases.csv"
MODELS = ["TFGFormer", "standard_mha", "without_msdf", "DilateFormer"]
DISPLAY = {
    "TFGFormer": "TFGFormer (MSDF)",
    "standard_mha": "Standard MHA",
    "without_msdf": "No Transformer",
    "DilateFormer": "DilateFormer",
}
COLORS = {
    "TFGFormer": "#e76f51",
    "standard_mha": "#f4a261",
    "without_msdf": "#8d99ae",
    "DilateFormer": "#457b9d",
}


def load_model(model: str) -> dict[str, np.ndarray]:
    path = RUNS / model / "S75" / "seed_0" / "test_predictions.npz"
    with np.load(path) as archive:
        return {key: archive[key] for key in ("target", "prediction", "observed", "window_id")}


def load_cases() -> list[dict]:
    with CASE_FILE.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [{
        "difficulty_quantile": float(row["difficulty_quantile"]),
        "sample_index": int(row["sample_index"]),
        "window_id": row["window_id"],
        "sensor_1based": int(row["sensor_1based"]),
    } for row in rows]


def amplitude(signal: np.ndarray) -> np.ndarray:
    result = np.abs(np.fft.rfft(signal - signal.mean())) / signal.size
    result[1:-1] *= 2
    return result


def validate(arrays: dict[str, dict[str, np.ndarray]]) -> None:
    reference = arrays["TFGFormer"]
    for model in MODELS[1:]:
        if not np.array_equal(reference["window_id"], arrays[model]["window_id"]):
            raise ValueError(f"{model} has a different test-window order")
        if not np.array_equal(reference["target"], arrays[model]["target"]):
            raise ValueError(f"{model} has different test targets")
        if not np.array_equal(reference["observed"], arrays[model]["observed"]):
            raise ValueError(f"{model} has a different missing-channel mask")


def collect_metrics(cases: list[dict], arrays: dict[str, dict[str, np.ndarray]]) -> list[dict]:
    frequency = np.fft.rfftfreq(1024, .1)
    band = frequency <= 4
    rows = []
    for case in cases:
        sample = case["sample_index"]
        channel = case["sensor_1based"] - 1
        truth = arrays["TFGFormer"]["target"][sample, 0, channel]
        truth_amplitude = amplitude(truth)[band]
        denominator = np.linalg.norm(truth_amplitude)
        for model in MODELS:
            prediction = arrays[model]["prediction"][sample, 0, channel]
            rows.append({
                **case,
                "model": model,
                "RMSE_g": float(np.sqrt(np.mean((prediction - truth) ** 2))),
                "MAE_g": float(np.mean(np.abs(prediction - truth))),
                "relative_0_4Hz_amplitude_error": float(
                    np.linalg.norm(amplitude(prediction)[band] - truth_amplitude) / denominator
                ) if denominator else None,
            })
    with (OUT / "four_model_gallery_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def lookup(rows: list[dict], sample: int, model: str) -> dict:
    return next(row for row in rows if row["sample_index"] == sample and row["model"] == model)


def plot_waveforms(cases: list[dict], arrays: dict[str, dict[str, np.ndarray]], rows: list[dict]) -> None:
    time = np.arange(1024) / 10
    fig, axes = plt.subplots(len(cases), len(MODELS), figsize=(20, 23), sharex=True)
    for row_index, case in enumerate(cases):
        sample = case["sample_index"]
        channel = case["sensor_1based"] - 1
        truth = arrays["TFGFormer"]["target"][sample, 0, channel]
        signals = [truth] + [arrays[model]["prediction"][sample, 0, channel] for model in MODELS]
        low = min(float(signal.min()) for signal in signals)
        high = max(float(signal.max()) for signal in signals)
        padding = max((high - low) * .06, 1e-6)
        for column, model in enumerate(MODELS):
            axis = axes[row_index, column]
            prediction = arrays[model]["prediction"][sample, 0, channel]
            metrics = lookup(rows, sample, model)
            axis.plot(time, truth, color="#111111", lw=1.15)
            axis.plot(time, prediction, color=COLORS[model], lw=.9)
            axis.set_ylim(low - padding, high + padding)
            axis.grid(alpha=.18)
            axis.text(.02, .96, f"RMSE={metrics['RMSE_g']:.4g}", transform=axis.transAxes,
                      ha="left", va="top", fontsize=9,
                      bbox=dict(boxstyle="round,pad=.2", facecolor="white", alpha=.72, edgecolor="none"))
            if row_index == 0:
                axis.set_title(DISPLAY[model], color=COLORS[model], fontsize=14, fontweight="bold")
            if column == 0:
                axis.set_ylabel(
                    f"q={100*case['difficulty_quantile']:.0f}%\nsample {sample}\nsensor {channel+1:02d}\n\nAcceleration (g)",
                    fontsize=10,
                )
            if row_index == len(cases) - 1:
                axis.set_xlabel("Time (s)")
    legend = [
        Line2D([0], [0], color="#111111", lw=1.5, label="Measured"),
        Line2D([0], [0], color="#666666", lw=1.2, label="Model reconstruction (column color)"),
    ]
    fig.legend(handles=legend, loc="upper center", ncol=2, bbox_to_anchor=(.5, .985))
    fig.suptitle("V13  S75 four-model time-domain reconstruction matrix · seed 0", fontsize=20, y=.998)
    fig.tight_layout(rect=(0, 0, 1, .965))
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"V13_four_model_waveform_matrix.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_spectra(cases: list[dict], arrays: dict[str, dict[str, np.ndarray]], rows: list[dict]) -> None:
    frequency = np.fft.rfftfreq(1024, .1)
    fig, axes = plt.subplots(len(cases), len(MODELS), figsize=(20, 23), sharex=True)
    for row_index, case in enumerate(cases):
        sample = case["sample_index"]
        channel = case["sensor_1based"] - 1
        truth = arrays["TFGFormer"]["target"][sample, 0, channel]
        truth_amplitude = amplitude(truth)
        model_amplitudes = [amplitude(arrays[model]["prediction"][sample, 0, channel]) for model in MODELS]
        band = frequency <= 5
        high = max(float(truth_amplitude[band].max()),
                   max(float(value[band].max()) for value in model_amplitudes))
        for column, (model, model_amplitude) in enumerate(zip(MODELS, model_amplitudes)):
            axis = axes[row_index, column]
            metrics = lookup(rows, sample, model)
            axis.plot(frequency, truth_amplitude, color="#111111", lw=1.15)
            axis.plot(frequency, model_amplitude, color=COLORS[model], lw=.9)
            axis.axvspan(0, 4, color="#adb5bd", alpha=.07)
            axis.set_xlim(0, 5)
            axis.set_ylim(-.02 * high, 1.06 * high)
            axis.grid(alpha=.18)
            axis.text(.02, .96, f"0–4 Hz err={metrics['relative_0_4Hz_amplitude_error']:.3f}",
                      transform=axis.transAxes, ha="left", va="top", fontsize=9,
                      bbox=dict(boxstyle="round,pad=.2", facecolor="white", alpha=.72, edgecolor="none"))
            if row_index == 0:
                axis.set_title(DISPLAY[model], color=COLORS[model], fontsize=14, fontweight="bold")
            if column == 0:
                axis.set_ylabel(
                    f"q={100*case['difficulty_quantile']:.0f}%\nsample {sample}\nsensor {channel+1:02d}\n\nAmplitude (g)",
                    fontsize=10,
                )
            if row_index == len(cases) - 1:
                axis.set_xlabel("Frequency (Hz)")
    legend = [
        Line2D([0], [0], color="#111111", lw=1.5, label="Measured"),
        Line2D([0], [0], color="#666666", lw=1.2, label="Model reconstruction (column color)"),
    ]
    fig.legend(handles=legend, loc="upper center", ncol=2, bbox_to_anchor=(.5, .985))
    fig.suptitle("V14  S75 four-model spectrum reconstruction matrix · seed 0", fontsize=20, y=.998)
    fig.tight_layout(rect=(0, 0, 1, .965))
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"V14_four_model_spectrum_matrix.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    arrays = {model: load_model(model) for model in MODELS}
    validate(arrays)
    cases = load_cases()
    rows = collect_metrics(cases, arrays)
    plot_waveforms(cases, arrays, rows)
    plot_spectra(cases, arrays, rows)
    print(OUT / "V13_four_model_waveform_matrix.png")
    print(OUT / "V14_four_model_spectrum_matrix.png")


if __name__ == "__main__":
    main()
