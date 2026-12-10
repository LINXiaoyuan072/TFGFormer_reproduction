"""Render presentation-ready S25 paper/reproduction comparison figures.

The paper panels use the five Hardanger TFGFormer observations transcribed from
the authors' Source Data.  The reproduction marker uses the official-style
batch-mean global metric.  Missing-only metrics are kept in the diagnostic
dashboard and are never presented as a direct paper comparison.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RUN = (
    ROOT
    / "results/course_reproduction/hardanger_full/TFGFormer/S25/seed_0_resume_epoch58_v2"
)
OUT = ROOT / "reports/course_reproduction/S25_paper_comparison"
PAPER_SOURCE = ROOT / "results/paper_source_hardanger_metrics.json"

PAPER_COLOR = "#6c757d"
REPRO_COLOR = "#e76f51"
TRUTH_COLOR = "#202020"
GRID_COLOR = "#d9d9d9"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.labelsize": 10.5,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.facecolor": "white",
        }
    )


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.png", dpi=260, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def paper_s25_values(source: dict, figure: str) -> np.ndarray:
    # Rows 2:7 are the five S25 runs; last column is TFGFormer.
    return np.asarray([float(row[-1]) for row in source[figure][2:7]])


def metric_comparison(metrics: dict, source: dict) -> dict:
    definitions = [
        ("MAE", "FigureS3", "MAE_g", "MAE (g)"),
        ("RMSE", "FigureS4", "RMSE_g", "RMSE (g)"),
        ("RE", "Figure4", "RE_ratio", "Relative error"),
    ]
    reproduction = metrics["official_batch_mean_global"]
    summary: dict[str, dict] = {}
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))
    for axis, (short, figure, key, ylabel) in zip(axes, definitions):
        paper = paper_s25_values(source, figure)
        repro = float(reproduction[key])
        mean = float(paper.mean())
        std = float(paper.std(ddof=1))
        summary[short] = {
            "paper_runs": paper.tolist(),
            "paper_mean": mean,
            "paper_sample_std": std,
            "reproduction": repro,
            "reproduction_vs_paper_percent": 100.0 * (repro / mean - 1.0),
        }

        box = axis.boxplot(
            [paper],
            positions=[0],
            widths=0.44,
            patch_artist=True,
            showmeans=True,
            meanprops={"marker": "o", "markerfacecolor": "white", "markeredgecolor": PAPER_COLOR},
            medianprops={"color": "white", "linewidth": 1.8},
            whiskerprops={"color": PAPER_COLOR},
            capprops={"color": PAPER_COLOR},
        )
        box["boxes"][0].set(facecolor=PAPER_COLOR, alpha=0.78, edgecolor=PAPER_COLOR)
        jitter = np.linspace(-0.075, 0.075, len(paper))
        axis.scatter(jitter, paper, color="#343a40", s=23, zorder=4, label="Paper runs")
        axis.scatter([1], [repro], marker="D", color=REPRO_COLOR, s=78, zorder=5, label="This reproduction")
        axis.axhline(mean, color=PAPER_COLOR, linestyle="--", linewidth=1, alpha=0.8)
        axis.annotate(
            f"{repro:.4g}\n({100*(repro/mean-1):+.1f}% vs paper mean)",
            (1, repro),
            xytext=(0, 13),
            textcoords="offset points",
            ha="center",
            color=REPRO_COLOR,
            fontsize=9,
        )
        axis.set(
            xticks=[0, 1],
            xticklabels=["Paper\n(n=5)", "Reproduction\n(n=1)"],
            ylabel=ylabel,
            title=short,
            xlim=(-0.55, 1.55),
        )
        axis.grid(axis="y", color=GRID_COLOR, alpha=0.65)

    fig.suptitle("Hardanger Bridge · S25 · TFGFormer: paper vs reproduction", fontsize=15, y=1.03)
    fig.text(
        0.5,
        -0.035,
        "Paper: five Source-Data runs. Reproduction: one 200-epoch run, official-style batch-mean global metrics.",
        ha="center",
        fontsize=9.5,
        color="#495057",
    )
    fig.tight_layout()
    save(fig, "01_S25_metrics_paper_vs_reproduction")
    return summary


def normalized_comparison(summary: dict) -> None:
    labels = ["MAE", "RMSE", "RE"]
    values = [100 * summary[label]["reproduction"] / summary[label]["paper_mean"] for label in labels]
    fig, axis = plt.subplots(figsize=(7.4, 4.4))
    bars = axis.barh(labels, values, color=REPRO_COLOR, alpha=0.88, height=0.56)
    axis.axvline(100, color=PAPER_COLOR, linestyle="--", linewidth=1.5, label="Paper mean = 100%")
    for bar, value in zip(bars, values):
        axis.text(value + 1.5, bar.get_y() + bar.get_height() / 2, f"{value:.1f}%", va="center", fontweight="bold")
    axis.set(
        xlabel="Reproduction metric / paper mean (%) · lower is better",
        title="S25 error relative to the paper mean",
        xlim=(0, 112),
    )
    axis.invert_yaxis()
    axis.grid(axis="x", color=GRID_COLOR, alpha=0.65)
    axis.legend(loc="lower right")
    fig.tight_layout()
    save(fig, "02_S25_normalized_to_paper")


def training_curve(history: list[dict], metrics: dict) -> None:
    epochs = np.asarray([row["epoch"] for row in history])
    train = np.asarray([row["train_loss"] for row in history])
    val = np.asarray([row["val_loss"] for row in history])
    best_epoch = int(metrics["best_epoch"])
    best_loss = float(metrics["best_val_loss"])
    fig, axis = plt.subplots(figsize=(8.6, 4.6))
    axis.plot(epochs, train, color="#457b9d", lw=1.25, label="Training loss")
    axis.plot(epochs, val, color=REPRO_COLOR, lw=1.15, label="Validation loss")
    axis.axvline(best_epoch, color="#2a9d8f", linestyle="--", lw=1.25)
    axis.scatter([best_epoch], [best_loss], color="#2a9d8f", s=48, zorder=4)
    axis.annotate(
        f"Best checkpoint\nepoch {best_epoch}\nval={best_loss:.3e}",
        (best_epoch, best_loss),
        xytext=(-72, 35),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->", "color": "#2a9d8f"},
        fontsize=9,
    )
    axis.set(
        xlabel="Epoch",
        ylabel="Joint time-frequency loss",
        yscale="log",
        title="TFGFormer training convergence · Hardanger S25",
    )
    axis.grid(color=GRID_COLOR, alpha=0.6)
    axis.legend()
    fig.tight_layout()
    save(fig, "03_S25_training_curve")


def diagnostic_dashboard(metrics: dict) -> dict:
    # Loading only the required members avoids materialising the 0.6 GiB input array.
    with np.load(RUN / "test_predictions.npz") as archive:
        target = archive["target"]
        prediction = archive["prediction"]
        observed_first = archive["observed"][0, 0, :, 0]

    missing_channels = np.flatnonzero(~observed_first)
    target_missing = target[:, 0, missing_channels]
    pred_missing = prediction[:, 0, missing_channels]
    sample_rmse = np.sqrt(np.mean((pred_missing - target_missing) ** 2, axis=(1, 2)))
    ranked = np.argsort(sample_rmse)
    sample = int(ranked[len(ranked) // 2])
    channel = int(missing_channels[0])
    y = target[sample, 0, channel]
    p = prediction[sample, 0, channel]
    time = np.arange(y.size) / 10.0
    frequency = np.fft.rfftfreq(y.size, d=0.1)

    fig = plt.figure(figsize=(13.6, 8.2))
    grid = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.25)
    wave = fig.add_subplot(grid[0, 0])
    spectrum = fig.add_subplot(grid[0, 1])
    scatter = fig.add_subplot(grid[1, 0])
    channels = fig.add_subplot(grid[1, 1])

    wave.plot(time, y, color=TRUTH_COLOR, lw=1.2, label="Measured")
    wave.plot(time, p, color=REPRO_COLOR, lw=0.9, alpha=0.9, label="Reconstructed")
    wave.set(
        xlabel="Time (s)",
        ylabel="Vertical acceleration (g)",
        title=f"Median-error test window · channel {channel + 1:02d}\nRMSE={sample_rmse[sample]:.3g} g",
    )
    wave.grid(color=GRID_COLOR, alpha=0.5)
    wave.legend()

    for name, signal, color, width in [
        ("Measured", y, TRUTH_COLOR, 1.2),
        ("Reconstructed", p, REPRO_COLOR, 1.0),
    ]:
        amplitude = np.abs(np.fft.rfft(signal - signal.mean())) / signal.size
        amplitude[1:-1] *= 2
        spectrum.plot(frequency, amplitude, color=color, lw=width, label=name)
    spectrum.axvspan(0, 4, color="#adb5bd", alpha=0.12, label="0–4 Hz band")
    spectrum.set(
        xlim=(0, 5),
        xlabel="Frequency (Hz)",
        ylabel="Single-sided amplitude (g)",
        title="Frequency-spectrum fidelity",
    )
    spectrum.grid(color=GRID_COLOR, alpha=0.5)
    spectrum.legend()

    true_flat = target_missing.reshape(-1)
    pred_flat = pred_missing.reshape(-1)
    step = max(1, len(true_flat) // 45000)
    scatter.scatter(true_flat[::step], pred_flat[::step], s=2.2, alpha=0.14, color=REPRO_COLOR, rasterized=True)
    low = float(min(true_flat.min(), pred_flat.min()))
    high = float(max(true_flat.max(), pred_flat.max()))
    scatter.plot([low, high], [low, high], color=TRUTH_COLOR, linestyle="--", lw=1, label="Ideal y=x")
    missing_metrics = metrics["official_batch_mean_missing_only"]
    scatter.set(
        xlabel="Measured acceleration (g)",
        ylabel="Reconstructed acceleration (g)",
        title=(
            "Missing positions only\n"
            f"R²={missing_metrics['R2_flattened']:.4f} · "
            f"MAE={missing_metrics['MAE_g']:.3g} g · RMSE={missing_metrics['RMSE_g']:.3g} g"
        ),
    )
    scatter.grid(color=GRID_COLOR, alpha=0.5)
    scatter.legend()

    # Accumulate squared error in chunks to avoid another full-size temporary array.
    squared_sum = np.zeros(target.shape[2], dtype=np.float64)
    count = 0
    for start in range(0, len(target), 128):
        delta = prediction[start : start + 128, 0].astype(np.float64) - target[start : start + 128, 0]
        squared_sum += np.sum(delta * delta, axis=(0, 2))
        count += delta.shape[0] * delta.shape[2]
    channel_rmse = np.sqrt(squared_sum / count)
    colors = [REPRO_COLOR if index in missing_channels else "#90a4ae" for index in range(16)]
    channels.bar(np.arange(1, 17), channel_rmse, color=colors, width=0.72)
    channels.set(
        xticks=np.arange(1, 17),
        xlabel="Model channel",
        ylabel="RMSE (g)",
        title="Per-channel reconstruction error\nred = missing channel; grey = observed/preserved",
    )
    channels.grid(axis="y", color=GRID_COLOR, alpha=0.5)

    fig.suptitle("Hardanger Bridge · S25 reconstruction evidence", fontsize=15, y=0.99)
    save(fig, "04_S25_reconstruction_dashboard")
    return {
        "selected_sample_index": sample,
        "selected_window_id_rank": "median missing-channel RMSE",
        "selected_channel_one_based": channel + 1,
        "missing_channels_one_based": (missing_channels + 1).tolist(),
        "selected_sample_rmse_g": float(sample_rmse[sample]),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    setup_style()
    metrics = json.loads((RUN / "metrics.json").read_text())
    history = json.loads((RUN / "history.json").read_text())
    source = json.loads(PAPER_SOURCE.read_text())
    summary = metric_comparison(metrics, source)
    normalized_comparison(summary)
    training_curve(history, metrics)
    selection = diagnostic_dashboard(metrics)
    report = {
        "run": str(RUN.relative_to(ROOT)),
        "comparison_metric_scope": "official-style batch-mean global",
        "paper_sample_size": 5,
        "reproduction_sample_size": 1,
        "metrics": summary,
        "diagnostic_selection": selection,
        "interpretation_limit": (
            "The reproduction is a single run and may differ from the paper in exact months, "
            "split, seed, and optimizer trajectory; compare scale and trend, not superiority."
        ),
    }
    (OUT / "comparison_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
