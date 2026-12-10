"""Create supplementary figures that isolate Transformer efficiency/importance."""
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
MODELS = ["TFGFormer", "standard_mha", "without_msdf", "DilateFormer"]
DISPLAY = {
    "TFGFormer": "TFGFormer\n(MSDF)",
    "standard_mha": "Standard\nMHA",
    "without_msdf": "No\nTransformer",
    "DilateFormer": "DilateFormer",
}
COLORS = {
    "TFGFormer": "#e76f51",
    "standard_mha": "#f4a261",
    "without_msdf": "#8d99ae",
    "DilateFormer": "#457b9d",
}


def completed(model: str) -> list[Path]:
    result = []
    for path in sorted((RUNS / model / "S75").glob("seed_*/run.json")):
        run = json.loads(path.read_text())
        if run.get("status") == "completed":
            result.append(path.parent)
    return result


def efficiency_rows() -> list[dict]:
    rows = []
    for model in MODELS:
        for folder in completed(model):
            run = json.loads((folder / "run.json").read_text())
            start_epoch = int(run.get("resolved", {}).get("start_epoch", 0))
            executed_epochs = int(run["last_epoch"]) - start_epoch
            rows.append({
                "model": model,
                "seed": int(folder.name.split("_")[-1]),
                "executed_epochs_in_this_process": executed_epochs,
                "elapsed_seconds": float(run["elapsed_seconds"]),
                "effective_seconds_per_executed_epoch": float(run["elapsed_seconds"]) / executed_epochs,
                "parameter_count_recorded": int(run["parameter_count"]),
                "note": "elapsed time includes fixed test evaluation and report generation",
            })
    with (OUT / "training_efficiency_runs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def grouped(rows: list[dict], model: str, key: str) -> np.ndarray:
    return np.asarray([row[key] for row in rows if row["model"] == model], dtype=float)


def v8_training_efficiency(rows: list[dict]) -> dict:
    values = [grouped(rows, model, "effective_seconds_per_executed_epoch") for model in MODELS]
    means = np.asarray([group.mean() for group in values])
    stds = np.asarray([group.std(ddof=1) for group in values])
    x = np.arange(len(MODELS))
    fig, axis = plt.subplots(figsize=(8.7, 5.3))
    axis.bar(x, means, yerr=stds, capsize=5, color=[COLORS[m] for m in MODELS], alpha=.82)
    for position, group in zip(x, values):
        axis.scatter(np.full(len(group), position), group, color="black", s=24, zorder=4)
    improvement = 100 * (1 - means[0] / means[1])
    axis.annotate(
        f"MSDF: {improvement:.1f}% lower effective time\nthan standard MHA",
        xy=(0, means[0]), xytext=(1.32, 66), ha="center",
        arrowprops=dict(arrowstyle="->", color="#9b2226", lw=1.4), color="#9b2226",
    )
    axis.set(xticks=x, xticklabels=[DISPLAY[m] for m in MODELS],
             ylabel="Effective wall time / executed epoch (s)",
             title="V8  S75 computational efficiency (mean ± sample SD; n=3)")
    axis.grid(axis="y", alpha=.22)
    fig.text(.5, .01, "Run elapsed time ÷ epochs executed; includes fixed test/report overhead.",
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, .035, 1, 1))
    fig.savefig(OUT / "V8_training_efficiency.png", dpi=240)
    plt.close(fig)
    return {model: {"mean": float(mean), "sample_std": float(std)}
            for model, mean, std in zip(MODELS, means, stds)}


def v9_accuracy_time_pareto(rows: list[dict]) -> list[dict]:
    table = []
    fig, axis = plt.subplots(figsize=(8.5, 5.7))
    offsets = {
        "TFGFormer": (7, -14),
        "standard_mha": (7, 8),
        "without_msdf": (7, -15),
        "DilateFormer": (7, 8),
    }
    for model in MODELS:
        times = grouped(rows, model, "effective_seconds_per_executed_epoch")
        re_values = []
        for folder in completed(model):
            metrics = json.loads((folder / "metrics.json").read_text())
            re_values.append(float(metrics["official_batch_mean_global"]["RE_ratio"]))
        re_values = np.asarray(re_values)
        row = {
            "model": model,
            "time_mean_seconds_per_epoch": float(times.mean()),
            "time_sample_std": float(times.std(ddof=1)),
            "RE_mean": float(re_values.mean()),
            "RE_sample_std": float(re_values.std(ddof=1)),
        }
        table.append(row)
        axis.errorbar(row["time_mean_seconds_per_epoch"], row["RE_mean"],
                      xerr=row["time_sample_std"], yerr=row["RE_sample_std"],
                      fmt="o", ms=10, capsize=4, color=COLORS[model])
        axis.annotate(DISPLAY[model].replace("\n", " "),
                      (row["time_mean_seconds_per_epoch"], row["RE_mean"]),
                      textcoords="offset points", xytext=offsets[model], fontsize=10)
    axis.set(xlabel="Effective wall time / executed epoch (s)  ← faster",
             ylabel="S75 RE ratio (official batch-mean global)  ↓ better",
             title="V9  Accuracy–time trade-off at 75% missing")
    axis.grid(alpha=.22)
    fig.text(.5, .01, "Time proxy includes fixed test/report overhead; lower-left is preferable.",
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, .035, 1, 1))
    fig.savefig(OUT / "V9_accuracy_time_pareto.png", dpi=240)
    plt.close(fig)
    with (OUT / "accuracy_time_pareto.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    return table


def channel_rmse(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(folder / "test_predictions.npz") as archive:
        target = archive["target"][:, 0]
        prediction = archive["prediction"][:, 0]
        missing = np.flatnonzero(~archive["observed"][0, 0, :, 0])
    rmse = np.sqrt(np.mean((prediction[:, missing] - target[:, missing]) ** 2, axis=(0, 2)))
    return missing, rmse


def v10_sensorwise_ablation() -> list[dict]:
    selected = ["TFGFormer", "standard_mha", "without_msdf"]
    per_model = {}
    missing_reference = None
    raw_rows = []
    for model in selected:
        run_values = []
        for folder in completed(model):
            missing, rmse = channel_rmse(folder)
            if missing_reference is None:
                missing_reference = missing
            elif not np.array_equal(missing_reference, missing):
                raise ValueError("S75 missing-channel masks differ across runs")
            run_values.append(rmse)
            seed = int(folder.name.split("_")[-1])
            for channel, value in zip(missing, rmse):
                raw_rows.append({"model": model, "seed": seed, "sensor_1based": int(channel + 1),
                                 "RMSE_g": float(value)})
        per_model[model] = np.asarray(run_values).mean(axis=0)
    with (OUT / "sensorwise_ablation_runs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(raw_rows[0]))
        writer.writeheader()
        writer.writerows(raw_rows)

    comparisons = ["standard_mha", "without_msdf"]
    improvement = np.asarray([
        100 * (per_model[baseline] - per_model["TFGFormer"]) / per_model[baseline]
        for baseline in comparisons
    ])
    fig, axis = plt.subplots(figsize=(12, 3.6))
    bound = max(5, float(np.ceil(np.max(np.abs(improvement)) / 5) * 5))
    image = axis.imshow(improvement, aspect="auto", cmap="RdBu", vmin=-bound, vmax=bound)
    for row in range(improvement.shape[0]):
        for column in range(improvement.shape[1]):
            value = improvement[row, column]
            axis.text(column, row, f"{value:+.1f}%", ha="center", va="center",
                      color="white" if abs(value) > .55 * bound else "black", fontsize=8.5)
    axis.set(xticks=np.arange(len(missing_reference)),
             xticklabels=[f"S{channel + 1:02d}" for channel in missing_reference],
             yticks=np.arange(2),
             yticklabels=["vs Standard MHA", "vs No Transformer"],
             xlabel="Missing sensor", title="V10  TFGFormer sensor-wise RMSE reduction at S75 (positive = better)")
    colorbar = fig.colorbar(image, ax=axis, pad=.02)
    colorbar.set_label("RMSE reduction (%)")
    fig.tight_layout()
    fig.savefig(OUT / "V10_sensorwise_transformer_gain.png", dpi=240)
    plt.close(fig)
    return raw_rows


def main() -> None:
    rows = efficiency_rows()
    efficiency = v8_training_efficiency(rows)
    pareto = v9_accuracy_time_pareto(rows)
    sensor_rows = v10_sensorwise_ablation()
    summary = {
        "efficiency_seconds_per_executed_epoch": efficiency,
        "TFGFormer_vs_standard_MHA_time_reduction_percent":
            100 * (1 - efficiency["TFGFormer"]["mean"] / efficiency["standard_mha"]["mean"]),
        "pareto_rows": pareto,
        "sensorwise_rows": len(sensor_rows),
        "claim_boundary": "TFGFormer/MSDF is faster than standard global MHA, not faster than every baseline; elapsed time includes fixed evaluation/report overhead.",
    }
    (OUT / "transformer_importance_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
