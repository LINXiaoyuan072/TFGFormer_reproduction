"""Aggregate the 24-run one-day course matrix and create V1-V7 figures.

Main/paper comparisons use the released-code-compatible, official-style
batch-mean global metrics. Missing-only metrics are exported separately and
used for reconstruction diagnostics, so the two scopes are never conflated.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results/course_one_day_20261202"
OUT = ROOT / "reports/course_one_day_20261202"
OUT.mkdir(parents=True, exist_ok=True)

SCENARIOS = ["S25", "S50", "S75"]
MAIN_MODELS = ["TFGFormer", "DilateFormer"]
ABLATIONS = ["TFGFormer", "standard_mha", "without_msdf"]
COLORS = {
    "TFGFormer": "#e76f51",
    "DilateFormer": "#457b9d",
    "standard_mha": "#f4a261",
    "without_msdf": "#8d99ae",
}
DISPLAY = {
    "TFGFormer": "TFGFormer (MSDF)",
    "DilateFormer": "DilateFormer",
    "standard_mha": "Standard MHA",
    "without_msdf": "No Transformer",
}
METRICS = ["MAE_g", "RMSE_g", "RE_ratio", "R2_flattened", "SNR_dB"]


def completed(label: str, scenario: str) -> list[Path]:
    folders = []
    base = RUNS / label / scenario
    for path in sorted(base.glob("seed_*/run.json")):
        run = json.loads(path.read_text())
        if run.get("status") == "completed":
            folders.append(path.parent)
    return folders


def read_metrics(folder: Path) -> dict:
    return json.loads((folder / "metrics.json").read_text())


def metric(folder: Path, key: str = "RE_ratio", scope: str = "official_batch_mean_global") -> float:
    return float(read_metrics(folder)[scope][key])


def mean_std(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(array.std(ddof=1)) if len(array) > 1 else 0.0


def aggregate_tables() -> list[dict]:
    rows = []
    groups = [(model, scenario) for model in MAIN_MODELS for scenario in SCENARIOS]
    groups += [(model, "S75") for model in ABLATIONS[1:]]
    for model, scenario in groups:
        folders = completed(model, scenario)
        if not folders:
            continue
        row = {"model": model, "scenario": scenario, "n": len(folders)}
        for scope in ("official_batch_mean_global", "official_batch_mean_missing_only"):
            prefix = "global" if scope.endswith("global") else "missing_only"
            for key in METRICS:
                mean, std = mean_std([metric(folder, key, scope) for folder in folders])
                row[f"{prefix}_{key}_mean"] = mean
                row[f"{prefix}_{key}_sample_std"] = std
        runs = [json.loads((folder / "run.json").read_text()) for folder in folders]
        row["best_epoch_mean"], row["best_epoch_sample_std"] = mean_std(
            [float(run["best_epoch"]) for run in runs]
        )
        row["elapsed_minutes_mean"], row["elapsed_minutes_sample_std"] = mean_std(
            [float(run["elapsed_seconds"]) / 60 for run in runs]
        )
        rows.append(row)

    with (OUT / "mean_std_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "mean_std_summary.json").write_text(json.dumps(rows, indent=2) + "\n")

    paper = json.loads((ROOT / "results/paper_targets_hardanger.json").read_text())
    comparison = []
    paper_keys = {"MAE_g": "MAE_g_mean", "RMSE_g": "RMSE_g_mean", "RE_ratio": "RE_mean"}
    paper_std_keys = {
        "MAE_g": "MAE_g_sample_std",
        "RMSE_g": "RMSE_g_sample_std",
        "RE_ratio": "RE_sample_std",
    }
    for scenario in SCENARIOS:
        row = next(x for x in rows if x["model"] == "TFGFormer" and x["scenario"] == scenario)
        for key in ("MAE_g", "RMSE_g", "RE_ratio"):
            reproduced = row[f"global_{key}_mean"]
            target = float(paper[scenario][paper_keys[key]])
            comparison.append({
                "scenario": scenario,
                "metric": key,
                "reproduction_n": row["n"],
                "reproduction_mean": reproduced,
                "reproduction_sample_std": row[f"global_{key}_sample_std"],
                "paper_n": 5,
                "paper_mean": target,
                "paper_sample_std": float(paper[scenario][paper_std_keys[key]]),
                "reproduction_minus_paper_percent": 100 * (reproduced / target - 1),
            })
    with (OUT / "paper_comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    (OUT / "paper_comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    return rows


def v1_training_curves() -> None:
    fig, axis = plt.subplots(figsize=(9, 5.2))
    for label in ABLATIONS + ["DilateFormer"]:
        curves = []
        for folder in completed(label, "S75"):
            curves.append([row["val_loss"] for row in json.loads((folder / "history.json").read_text())])
        if not curves:
            continue
        length = min(map(len, curves))
        values = np.asarray([curve[:length] for curve in curves])
        mean = values.mean(axis=0)
        epochs = np.arange(1, length + 1)
        for curve in values:
            axis.plot(epochs, curve, color=COLORS[label], alpha=.13, lw=.7)
        axis.plot(epochs, mean, label=f"{DISPLAY[label]} mean (n={len(values)})",
                  color=COLORS[label], lw=2)
    axis.set(xlabel="Epoch", ylabel="Validation joint loss", yscale="log",
             title="V1  Hardanger S75 convergence (thick = mean; faint = individual seeds)")
    axis.grid(alpha=.22)
    axis.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "V1_training_curves.png", dpi=240)
    plt.close(fig)


def v2_main_boxplot() -> None:
    paper = json.loads((ROOT / "results/paper_targets_hardanger.json").read_text())
    fig, axis = plt.subplots(figsize=(9.5, 5.4))
    positions, values, colors = [], [], []
    rng = np.random.default_rng(20261203)
    for group, scenario in enumerate(SCENARIOS):
        center = group * 3 + 1.5
        for offset, model in zip((-.42, .42), MAIN_MODELS):
            position = center + offset
            run_values = [metric(folder) for folder in completed(model, scenario)]
            positions.append(position)
            values.append(run_values)
            colors.append(COLORS[model])
            jitter = rng.normal(0, .035, len(run_values))
            axis.scatter(position + jitter, run_values, color="black", s=22, zorder=4)
        target = paper[scenario]["RE_mean"]
        target_std = paper[scenario]["RE_sample_std"]
        axis.hlines(target, center - .95, center + .95, color="black", ls="--", lw=1.2)
        axis.fill_between([center - .95, center + .95], target - target_std, target + target_std,
                          color="black", alpha=.06)
    boxes = axis.boxplot(values, positions=positions, widths=.68, patch_artist=True,
                         showmeans=True, showfliers=False)
    for box, color in zip(boxes["boxes"], colors):
        box.set_facecolor(color)
        box.set_alpha(.72)
    axis.set(xticks=[1.5, 4.5, 7.5], xticklabels=["25%", "50%", "75%"],
             xlabel="Missing-channel rate", ylabel="RE ratio (official batch-mean global)",
             title="V2  Main results (n=3; dashed line = paper TFGFormer mean)")
    axis.grid(axis="y", alpha=.22)
    axis.legend([boxes["boxes"][0], boxes["boxes"][1]], [DISPLAY[x] for x in MAIN_MODELS])
    fig.tight_layout()
    fig.savefig(OUT / "V2_main_boxplot.png", dpi=240)
    plt.close(fig)


def paired_predictions() -> tuple[dict, dict, np.ndarray, int, int]:
    folders = {model: completed(model, "S75")[0] for model in MAIN_MODELS}
    arrays = {}
    for model, folder in folders.items():
        with np.load(folder / "test_predictions.npz") as archive:
            arrays[model] = {key: archive[key] for key in ("target", "prediction", "observed")}
    target = arrays["TFGFormer"]["target"]
    missing = np.flatnonzero(~arrays["TFGFormer"]["observed"][0, 0, :, 0])
    error = arrays["TFGFormer"]["prediction"][:, 0, missing] - target[:, 0, missing]
    sample_rmse = np.sqrt(np.mean(error ** 2, axis=(1, 2)))
    sample = int(np.argsort(sample_rmse)[len(sample_rmse) // 2])
    channel_rmse = np.sqrt(np.mean(error[sample] ** 2, axis=1))
    channel = int(missing[np.argsort(channel_rmse)[len(channel_rmse) // 2]])
    return folders, arrays, target, channel, sample


def v3_v4_v5() -> dict:
    folders, arrays, target, channel, sample = paired_predictions()
    time = np.arange(1024) / 10
    truth = target[sample, 0, channel]
    tfg = arrays["TFGFormer"]["prediction"][sample, 0, channel]
    dilate = arrays["DilateFormer"]["prediction"][sample, 0, channel]

    fig, axis = plt.subplots(figsize=(11, 4.8))
    axis.plot(time, truth, label="Measured", color="black", lw=1.35)
    axis.plot(time, tfg, label=DISPLAY["TFGFormer"], color=COLORS["TFGFormer"], lw=1)
    axis.plot(time, dilate, label=DISPLAY["DilateFormer"], color=COLORS["DilateFormer"], lw=1, alpha=.85)
    advantage = np.abs(dilate - truth) - np.abs(tfg - truth)
    separated = []
    for index in np.argsort(advantage)[::-1]:
        if all(abs(int(index) - old) > 60 for old in separated):
            separated.append(int(index))
        if len(separated) == 3:
            break
    for index in separated:
        axis.annotate("", xy=(time[index], tfg[index]), xytext=(time[index], dilate[index]),
                      arrowprops=dict(arrowstyle="->", color="#c1121f", lw=1.25))
    axis.set(xlabel="Time (s)", ylabel="Vertical acceleration (g)",
             title=f"V3  S75 representative reconstruction · sample {sample} · missing sensor {channel + 1:02d}")
    axis.legend()
    axis.grid(alpha=.22)
    fig.tight_layout()
    fig.savefig(OUT / "V3_waveform_comparison.png", dpi=240)
    plt.close(fig)

    frequencies = np.fft.rfftfreq(1024, .1)
    fig, axis = plt.subplots(figsize=(9.5, 5))
    for label, signal, color in [
        ("Measured", truth, "black"),
        (DISPLAY["TFGFormer"], tfg, COLORS["TFGFormer"]),
        (DISPLAY["DilateFormer"], dilate, COLORS["DilateFormer"]),
    ]:
        amplitude = np.abs(np.fft.rfft(signal - signal.mean())) / signal.size
        amplitude[1:-1] *= 2
        axis.plot(frequencies, amplitude, label=label, color=color, lw=1.05)
    axis.axvspan(0, 4, color="grey", alpha=.08, label="0–4 Hz analysis band")
    axis.set(xlim=(0, 5), xlabel="Frequency (Hz)", ylabel="Single-sided amplitude (g)",
             title=f"V4  S75 spectrum fidelity · sample {sample} · missing sensor {channel + 1:02d}")
    axis.legend()
    axis.grid(alpha=.22)
    fig.tight_layout()
    fig.savefig(OUT / "V4_spectrum_comparison.png", dpi=240)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5), sharex=True, sharey=True)
    for axis, model in zip(axes, MAIN_MODELS):
        prediction = arrays[model]["prediction"]
        observed = arrays[model]["observed"]
        true_missing = target[~observed]
        pred_missing = prediction[~observed]
        step = max(1, len(pred_missing) // 40000)
        axis.scatter(true_missing[::step], pred_missing[::step], s=2, alpha=.14,
                     color=COLORS[model], rasterized=True)
        low = float(min(true_missing.min(), pred_missing.min()))
        high = float(max(true_missing.max(), pred_missing.max()))
        axis.plot([low, high], [low, high], "k--", lw=1)
        metrics = read_metrics(folders[model])["model_missing_only"]
        axis.set(title=f"{DISPLAY[model]}\nR²={metrics['R2_flattened']:.4f}, "
                       f"MAE={metrics['MAE_g']:.3g}, RMSE={metrics['RMSE_g']:.3g}",
                 xlabel="Measured (g)", ylabel="Reconstructed (g)")
        axis.grid(alpha=.22)
    fig.suptitle("V5  S75 prediction–measurement scatter · all missing channels · seed 0")
    fig.tight_layout()
    fig.savefig(OUT / "V5_scatter_comparison.png", dpi=240)
    plt.close(fig)
    return {"sample_index": sample, "sensor_1based": channel + 1, "selection": "median TFGFormer sample RMSE; median missing-sensor RMSE within that sample"}


def v6_ablation() -> None:
    values = [[metric(folder) for folder in completed(label, "S75")] for label in ABLATIONS]
    means = [np.mean(group) for group in values]
    stds = [np.std(group, ddof=1) for group in values]
    x = np.arange(len(ABLATIONS))
    fig, axis = plt.subplots(figsize=(8.5, 5.1))
    axis.bar(x, means, yerr=stds, capsize=5, color=[COLORS[label] for label in ABLATIONS], alpha=.8)
    for position, group in zip(x, values):
        axis.scatter(np.full(len(group), position), group, color="black", s=23, zorder=4)
    axis.set(xticks=x, xticklabels=[DISPLAY[label] for label in ABLATIONS],
             ylabel="RE ratio (official batch-mean global)",
             title="V6  Transformer ablation at 75% missing (mean ± sample SD; n=3)")
    axis.grid(axis="y", alpha=.22)
    fig.tight_layout()
    fig.savefig(OUT / "V6_transformer_ablation.png", dpi=240)
    plt.close(fig)


def v7_spectral_fidelity() -> list[dict]:
    rows = []
    values = []
    for model in MAIN_MODELS:
        run_values = []
        for folder in completed(model, "S75"):
            with np.load(folder / "test_predictions.npz") as archive:
                truth = archive["target"][:, 0]
                prediction = archive["prediction"][:, 0]
                missing = np.flatnonzero(~archive["observed"][0, 0, :, 0])
            frequencies = np.fft.rfftfreq(1024, .1)
            band = frequencies <= 4
            target_amplitude = np.abs(np.fft.rfft(truth[:, missing], axis=-1))[..., band]
            pred_amplitude = np.abs(np.fft.rfft(prediction[:, missing], axis=-1))[..., band]
            value = float(np.sqrt(np.mean((pred_amplitude - target_amplitude) ** 2)) /
                          np.sqrt(np.mean(target_amplitude ** 2)))
            seed = int(folder.name.split("_")[-1])
            run_values.append(value)
            rows.append({"model": model, "seed": seed, "normalized_0_4Hz_amplitude_RMSE": value})
        values.append(run_values)
    with (OUT / "spectral_fidelity_runs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axis = plt.subplots(figsize=(7, 4.8))
    means = [np.mean(group) for group in values]
    stds = [np.std(group, ddof=1) for group in values]
    x = np.arange(2)
    axis.bar(x, means, yerr=stds, capsize=5, color=[COLORS[m] for m in MAIN_MODELS], alpha=.8)
    for position, group in zip(x, values):
        axis.scatter(np.full(len(group), position), group, color="black", s=23, zorder=4)
    axis.set(xticks=x, xticklabels=[DISPLAY[m] for m in MAIN_MODELS],
             ylabel="Normalized 0–4 Hz amplitude-spectrum RMSE",
             title="V7  S75 spectrum fidelity (mean ± sample SD; n=3)")
    axis.grid(axis="y", alpha=.22)
    fig.tight_layout()
    fig.savefig(OUT / "V7_spectral_fidelity.png", dpi=240)
    plt.close(fig)
    return rows


def write_readme(rows: list[dict], selection: dict) -> None:
    lines = [
        "# Hardanger one-day course reproduction results",
        "",
        "All values below are mean ± sample SD over three independent seeds.",
        "Main/paper comparison uses official-style batch-mean global metrics; diagnostic tables also retain missing-only metrics.",
        "",
        "| Model | Missing | RE | MAE (g) | RMSE (g) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {DISPLAY[row['model']]} | {row['scenario'][1:]}% | "
            f"{row['global_RE_ratio_mean']:.6f} ± {row['global_RE_ratio_sample_std']:.6f} | "
            f"{row['global_MAE_g_mean']:.6g} ± {row['global_MAE_g_sample_std']:.2g} | "
            f"{row['global_RMSE_g_mean']:.6g} ± {row['global_RMSE_g_sample_std']:.2g} |"
        )
    lines += [
        "",
        "## Figure index",
        "",
        "- V1: S75 validation-loss convergence.",
        "- V2: TFGFormer vs DilateFormer at 25/50/75% missing, with paper TFGFormer means.",
        f"- V3/V4: representative S75 sample {selection['sample_index']}, missing sensor {selection['sensor_1based']:02d}.",
        "- V5: prediction vs measurement over all S75 missing-channel values (seed 0).",
        "- V6: full MSDF vs standard MHA vs no-Transformer ablation.",
        "- V7: normalized 0–4 Hz amplitude-spectrum error.",
        "- V8: effective wall time per executed epoch (generated by plot_transformer_importance.py).",
        "- V9: S75 accuracy–time Pareto comparison (generated by plot_transformer_importance.py).",
        "- V10: sensor-wise Transformer ablation gains (generated by plot_transformer_importance.py).",
        "",
        "Representative trace selection was deterministic: " + selection["selection"] + ".",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    rows = aggregate_tables()
    v1_training_curves()
    v2_main_boxplot()
    selection = v3_v4_v5()
    v6_ablation()
    spectral_rows = v7_spectral_fidelity()
    write_readme(rows, selection)
    manifest = {
        "runs_root": str(RUNS),
        "output": str(OUT),
        "completed_runs": sum(len(completed(model, scenario)) for model, scenario in
                              [(m, s) for m in MAIN_MODELS for s in SCENARIOS] +
                              [(m, "S75") for m in ABLATIONS[1:]]),
        "independent_seeds_per_group": 3,
        "figure_trace_selection": selection,
        "spectral_run_count": len(spectral_rows),
        "metric_scope_for_paper_comparison": "official_batch_mean_global",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
