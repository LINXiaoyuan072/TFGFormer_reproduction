"""Stage 4/5 auditable trainer over a frozen Hardanger HDF5 manifest."""
from __future__ import annotations

import argparse
import collections
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import os
import random
import sys
import time
from pathlib import Path
from types import MethodType

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
NETWORK = ROOT / "upstream/TFGFormer-for-SHM/TFGFormer/HardangerBridge"
sys.path.insert(0, str(NETWORK))
sys.path.insert(0, str(ROOT / "scripts"))
from Network.TFGFormer import TFGFormer, weights_init_normal  # noqa: E402
from Utils.TimeFrequencyLoss import JointTimeFreqLoss  # noqa: E402
from model_variants import configure_gate_layout  # noqa: E402
from baseline_models import create_baseline, provenance  # noqa: E402


class ManifestDataset(Dataset):
    def __init__(self, protocol_dir: Path, split: str, scenario: str, preload: bool = True):
        self.protocol_dir, self.split = protocol_dir, split
        with (protocol_dir / "split_manifest.csv").open(newline="") as handle:
            self.rows = [row for row in csv.DictReader(handle) if row["split"] == split]
        masks = json.loads((protocol_dir / "masks.json").read_text())
        missing = [x - 1 for x in masks[scenario]["missing_channels_1based"]]
        self.observed = np.ones((1, 16, 1024), dtype=bool)
        self.observed[:, missing] = False
        self.handles = {}
        self.values = None
        if preload:
            manifest_digest = hashlib.sha256(
                (protocol_dir / "split_manifest.csv").read_bytes()
            ).hexdigest()[:12]
            cache_dir = protocol_dir / "array_cache"
            cache_dir.mkdir(exist_ok=True)
            cache_path = cache_dir / f"{split}_{manifest_digest}.npy"
            lock_path = cache_path.with_suffix(".lock")
            # Only one GPU process builds a missing cache. The other waits and
            # then performs one sequential read instead of repeating HDF5 I/O.
            with lock_path.open("a+b") as lock_handle:
                fcntl.flock(lock_handle, fcntl.LOCK_EX)
                if cache_path.exists():
                    self.values = np.load(cache_path, allow_pickle=False)
                    print(
                        f"CACHE_LOADED {split}: {len(self.rows)} windows "
                        f"({self.values.nbytes/2**30:.2f} GiB)", flush=True,
                    )
                    return
                self.values = np.empty((len(self.rows), 1, 16, 1024), dtype=np.float32)
                # Group all requested rows by file and issue one sorted
                # fancy-index read per HDF5. Dataset order is restored on write.
                grouped = collections.defaultdict(list)
                for output_index, row in enumerate(self.rows):
                    grouped[row["h5_path"]].append((int(row["h5_index"]), output_index))
                for relative_path, requests in sorted(grouped.items()):
                    requests.sort()
                    source_indices = [item[0] for item in requests]
                    output_indices = [item[1] for item in requests]
                    path = ROOT / relative_path
                    with h5py.File(path, "r", locking=False) as handle:
                        block = handle["windows"][source_indices]
                    self.values[output_indices, 0] = block
                temporary = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
                with temporary.open("wb") as cache_handle:
                    np.save(cache_handle, self.values, allow_pickle=False)
                    cache_handle.flush()
                    os.fsync(cache_handle.fileno())
                os.replace(temporary, cache_path)
                print(
                    f"PRELOADED {split}: {len(self.rows)} windows "
                    f"({self.values.nbytes/2**30:.2f} GiB)", flush=True,
                )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if self.values is not None:
            target = self.values[index]
        else:
            path = ROOT / row["h5_path"]
            key = str(path)
            if key not in self.handles:
                self.handles[key] = h5py.File(path, "r", locking=False)
            target = self.handles[key]["windows"][int(row["h5_index"])][None]
        observed = self.observed
        feature = np.where(observed, target, 0).astype(np.float32, copy=False)
        return (torch.from_numpy(feature), torch.from_numpy(target),
                torch.from_numpy(observed.copy()), row["window_id"])

    def __del__(self):
        for handle in getattr(self, "handles", {}).values():
            handle.close()


def seed_all(seed: int, benchmark: bool = False):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = benchmark


def atomic_torch_save(payload, path: Path):
    """Keep the previous checkpoint valid if the process dies during serialization."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def explicit_forward(model, x, observed):
    value = model.shallow_feature(x)
    for layer in model.layers:
        value = layer(value) + value
    raw = model.out_layer(value)
    return torch.where(observed, x, raw)


def zero_forward(self, x):
    return torch.zeros_like(x)


class StandardAttentionMSDF(torch.nn.Module):
    """Patch-token standard MHA replacement with the same input/output shape as MSDF."""
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Conv2d(32, 96, kernel_size=(2, 4), stride=(2, 4))
        self.blocks = torch.nn.ModuleList([
            torch.nn.TransformerEncoderLayer(
                d_model=96, nhead=3, dim_feedforward=384, dropout=0.0,
                activation="gelu", batch_first=True, norm_first=True,
            ) for _ in range(2)
        ])
        self.unembed = torch.nn.ConvTranspose2d(96, 32, kernel_size=(2, 4), stride=(2, 4))

    def forward(self, x):
        value = self.embed(x)
        batch, channels, height, width = value.shape
        value = value.flatten(2).transpose(1, 2)
        for block in self.blocks: value = block(value)
        return self.unembed(value.transpose(1, 2).reshape(batch, channels, height, width))


def configure_ablation(model, variant: str):
    if variant == "full":
        return
    attribute = {"without_fm": "FM", "without_gm": "GM", "without_msdf": "MSDF"}.get(variant)
    if attribute:
        for layer in model.layers:
            getattr(layer, attribute).forward = MethodType(zero_forward, getattr(layer, attribute))
        return
    if variant == "windowed_fm16":
        for layer in model.layers:
            layer.FM.window_size = 16
        return
    if variant == "standard_mha":
        for layer in model.layers: layer.MSDF = StandardAttentionMSDF()
        return
    raise ValueError(variant)


def pooled_metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    pred, true = pred.astype(np.float64), true.astype(np.float64)
    residual = pred - true
    error = np.sum(residual ** 2); energy = np.sum(true ** 2)
    variance = np.sum((true - true.mean()) ** 2)
    return {
        "MAE_g": float(np.mean(np.abs(residual))),
        "RMSE_g": float(np.sqrt(np.mean(residual ** 2))),
        "RE_ratio": float(np.sqrt(error / energy)) if energy else None,
        "R2_flattened": float(1 - error / variance) if variance else None,
        "SNR_dB": float(10 * np.log10(energy / error)) if error and energy else None,
    }


def spectral_metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    p = np.fft.rfft(pred.astype(np.float64), axis=-1)
    y = np.fft.rfft(true.astype(np.float64), axis=-1)
    amplitude_error = np.abs(p) - np.abs(y)
    complex_error = p - y
    return {"amplitude_RMSE": float(np.sqrt(np.mean(amplitude_error ** 2))),
            "complex_RMSE": float(np.sqrt(np.mean(np.abs(complex_error) ** 2)))}


def official_batch_mean_metrics(pred, true, batch_size, selected_channels=None):
    reports = []
    for start in range(0, len(true), batch_size):
        batch_pred, batch_true = pred[start:start+batch_size], true[start:start+batch_size]
        if selected_channels is not None:
            batch_pred = batch_pred[:, 0, selected_channels]
            batch_true = batch_true[:, 0, selected_channels]
        reports.append(pooled_metrics(batch_pred, batch_true))
    return {key: float(np.mean([row[key] for row in reports if row[key] is not None]))
            for key in reports[0]}


def render(output: Path, history: list[dict], target, pred, missing_channels, sample_scores):
    fig, axis = plt.subplots(figsize=(7, 4))
    for key in ["train_loss", "val_loss"]:
        axis.plot([x["epoch"] for x in history], [x[key] for x in history], label=key)
    axis.set(xlabel="Epoch", ylabel="Joint time-frequency loss", yscale="log")
    axis.grid(alpha=.2); axis.legend(); fig.tight_layout()
    fig.savefig(output / "loss.png", dpi=180); plt.close(fig)

    ranked = np.argsort(sample_scores)
    examples = [("best", ranked[0]), ("median", ranked[len(ranked)//2]), ("worst", ranked[-1])]
    channel = missing_channels[0]
    time_axis = np.arange(target.shape[-1]) / 10
    frequencies = np.fft.rfftfreq(target.shape[-1], .1)
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    for row_index, (label, sample) in enumerate(examples):
        y, p = target[sample, 0, channel], pred[sample, 0, channel]
        axes[row_index, 0].plot(time_axis, y, lw=1, label="Measured")
        axes[row_index, 0].plot(time_axis, p, lw=.9, label="Reconstructed", alpha=.8)
        axes[row_index, 0].set(title=f"{label} test window (RMSE={sample_scores[sample]:.3g} g)",
                               xlabel="Time (s)", ylabel="Vertical acceleration (g)")
        for name, signal in [("Measured", y), ("Reconstructed", p)]:
            amplitude = np.abs(np.fft.rfft(signal - signal.mean())) / len(signal)
            amplitude[1:-1] *= 2
            axes[row_index, 1].plot(frequencies, amplitude, lw=1, label=name)
        axes[row_index, 1].set(xlabel="Frequency (Hz)", ylabel="Amplitude (g)", title="Single-sided spectrum")
    axes[0, 0].legend(); axes[0, 1].legend()
    fig.tight_layout(); fig.savefig(output / "waveform_spectrum.png", dpi=180); plt.close(fig)

    channel_rmse = np.sqrt(np.mean((pred[:, 0] - target[:, 0]) ** 2, axis=(0, 2)))
    fig, axis = plt.subplots(figsize=(9, 3.8))
    colors = ["tab:red" if i in missing_channels else "tab:blue" for i in range(16)]
    axis.bar(np.arange(1, 17), channel_rmse, color=colors)
    axis.set(xticks=np.arange(1, 17), xlabel="Model channel", ylabel="RMSE (g)",
             title="Per-channel reconstruction error (red = missing)")
    axis.grid(axis="y", alpha=.2); fig.tight_layout()
    fig.savefig(output / "channel_error.png", dpi=180); plt.close(fig)

    median_sample = int(ranked[len(ranked)//2])
    error = np.abs(pred[median_sample, 0] - target[median_sample, 0])
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    image = axes[0].imshow(error, aspect="auto", origin="lower", extent=[0, 102.4, 1, 16], cmap="magma")
    axes[0].set(xlabel="Time (s)", ylabel="Model channel", title="Absolute-error heatmap (median test window)")
    fig.colorbar(image, ax=axes[0], label="|error| (g)")
    true_missing = target[:, 0, missing_channels].reshape(-1)
    pred_missing = pred[:, 0, missing_channels].reshape(-1)
    step = max(1, len(true_missing) // 50000)
    axes[1].scatter(true_missing[::step], pred_missing[::step], s=2, alpha=.12, rasterized=True)
    low = float(min(true_missing.min(), pred_missing.min())); high = float(max(true_missing.max(), pred_missing.max()))
    axes[1].plot([low, high], [low, high], "r--", lw=1, label="ideal")
    axes[1].set(xlabel="Measured acceleration (g)", ylabel="Reconstructed acceleration (g)",
                title="All missing positions (subsampled)")
    axes[1].legend(); axes[1].grid(alpha=.2)
    fig.tight_layout(); fig.savefig(output / "error_diagnostics.png", dpi=180); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--scenario", choices=["S25", "S50", "S75"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, help="Override only for smoke/diagnostic runs")
    parser.add_argument("--variant", choices=["full", "without_fm", "without_gm", "without_msdf", "windowed_fm16", "standard_mha"], default="full")
    parser.add_argument("--model", choices=["TFGFormer", "DenseNet", "DFCN", "SwinIR", "DilateFormer", "PMTC"], default="TFGFormer")
    parser.add_argument("--gate-layout", choices=["released", "channel"])
    parser.add_argument("--frequency-weight", type=float)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--clip-grad", type=float)
    parser.add_argument("--early-stopping-patience", type=int,
                        help="Stop after this many epochs without validation improvement")
    parser.add_argument("--resume-from", type=Path,
                        help="Warm-start model weights from a saved checkpoint; optimizer state is reset")
    parser.add_argument("--start-epoch", type=int,
                        help="Last completed checkpoint epoch; subsequent training starts at +1")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    config = json.loads(args.protocol.read_text())
    lr = args.learning_rate if args.learning_rate is not None else config["learning_rate"]
    freq_weight = args.frequency_weight if args.frequency_weight is not None else config["frequency_weight"]
    clip = args.clip_grad if args.clip_grad is not None else config["gradient_clip_norm"]
    gate = args.gate_layout or config["gate_layout"]
    epochs = args.epochs or config["epochs"]
    patience = (args.early_stopping_patience if args.early_stopping_patience is not None
                else config.get("early_stopping_patience"))
    if patience is not None and patience < 1:
        raise ValueError("early stopping patience must be positive")
    args.output.mkdir(parents=True)
    seed_all(args.seed)
    device = torch.device(args.device)
    datasets = {split: ManifestDataset(args.data, split, args.scenario) for split in ["train", "val", "test"]}
    generator = torch.Generator().manual_seed(args.seed)
    loaders = {
        split: DataLoader(dataset, batch_size=config["batch_size"],
                          shuffle=(split == "train" or
                                   (split == "val" and config.get("validation_shuffle", False))),
                          drop_last=(config["train_drop_last"] if split == "train" else
                                     config["validation_drop_last"] if split == "val" else False),
                          num_workers=0, generator=generator if split in {"train", "val"} else None)
        for split, dataset in datasets.items()
    }
    model = TFGFormer() if args.model == "TFGFormer" else create_baseline(args.model)
    changed_gates = configure_gate_layout(model, gate) if args.model == "TFGFormer" else 0
    if args.model == "TFGFormer":
        configure_ablation(model, args.variant)
    elif args.variant != "full" or gate != "released":
        raise ValueError("TFGFormer ablation/gate options cannot be applied to a baseline")
    model.apply(weights_init_normal)
    model = model.to(device)
    resume_checkpoint = None
    start_epoch = 0
    if args.resume_from is not None:
        resume_checkpoint = torch.load(args.resume_from, map_location=device, weights_only=True)
        model.load_state_dict(resume_checkpoint["model"])
        checkpoint_epoch = int(resume_checkpoint.get("epoch", 0))
        start_epoch = args.start_epoch if args.start_epoch is not None else checkpoint_epoch
        if start_epoch != checkpoint_epoch:
            raise ValueError(f"start epoch {start_epoch} does not match checkpoint epoch {checkpoint_epoch}")
    elif args.start_epoch is not None:
        raise ValueError("--start-epoch requires --resume-from")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=tuple(config["adam_betas"]))
    optimizer_state_restored = False
    if resume_checkpoint is not None and "optimizer" in resume_checkpoint:
        optimizer.load_state_dict(resume_checkpoint["optimizer"])
        optimizer_state_restored = True
    criterion = JointTimeFreqLoss(config["spatial_weight"], freq_weight)
    explicit_mask = config["explicit_mask"]
    if explicit_mask and args.model == "TFGFormer":
        predict = lambda x, m: explicit_forward(model, x, m)
    elif explicit_mask and hasattr(model, "raw"):
        predict = lambda x, m: torch.where(m, x, model.raw(x))
    elif explicit_mask:
        predict = lambda x, m: torch.where(m, x, model(x))
    else:
        predict = lambda x, m: model(x)
    protocol_sha = hashlib.sha256(args.protocol.read_bytes()).hexdigest()
    manifest_sha = hashlib.sha256((args.data / "split_manifest.csv").read_bytes()).hexdigest()
    run = {
        "status": "running", "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "resolved": {"epochs": epochs, "learning_rate": lr, "frequency_weight": freq_weight,
                     "spatial_weight": config["spatial_weight"], "gradient_clip_norm": clip,
                     "gate_layout": gate, "explicit_mask": explicit_mask,
                     "early_stopping_patience": patience,
                     "start_epoch": start_epoch, "warm_start": args.resume_from is not None,
                     "optimizer_state_restored": optimizer_state_restored},
        "config": config, "protocol_sha256": protocol_sha, "manifest_sha256": manifest_sha,
        "parameter_count": sum(p.numel() for p in model.parameters()), "changed_gates": changed_gates,
        "model_provenance": ({"implementation_provenance": "author released TFGFormer source"}
                             if args.model == "TFGFormer" else provenance(args.model)),
        "environment": {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
                        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        "split_counts": {k: len(v) for k, v in datasets.items()},
    }
    (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    history, best, best_epoch = [], float("inf"), None
    if resume_checkpoint is not None:
        parent_history = args.resume_from.parent / "history.json"
        if parent_history.exists():
            history = [row for row in json.loads(parent_history.read_text())
                       if int(row["epoch"]) <= start_epoch]
        best = float(resume_checkpoint.get("best_val_loss", resume_checkpoint["val_loss"]))
        best_epoch = int(resume_checkpoint.get("best_epoch", resume_checkpoint["epoch"]))
        atomic_torch_save({"model": model.state_dict(), "epoch": best_epoch, "val_loss": best},
                          args.output / "best.pt")
        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    start_time = time.monotonic()
    epochs_without_improvement = 0
    stopped_early = False
    try:
        for epoch in range(start_epoch + 1, epochs + 1):
            if config["epoch_reseed_42"]:
                seed_all(42, benchmark=True); generator.manual_seed(42)
            row = {"epoch": epoch}
            for split in ["train", "val"]:
                model.train(split == "train")
                total, count = 0.0, 0
                for feature, target, observed, _ in loaders[split]:
                    feature, target, observed = feature.to(device), target.to(device), observed.to(device)
                    with torch.set_grad_enabled(split == "train"):
                        prediction = predict(feature, observed)
                        loss = criterion(prediction, target)
                        if not torch.isfinite(loss):
                            raise FloatingPointError(f"nonfinite {split} loss at epoch {epoch}")
                        if split == "train":
                            optimizer.zero_grad(set_to_none=True); loss.backward()
                            if clip is not None:
                                torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
                            optimizer.step()
                    total += loss.item() * len(feature); count += len(feature)
                row[split + "_loss"] = total / count
            if row["val_loss"] < best:
                best, best_epoch = row["val_loss"], epoch
                epochs_without_improvement = 0
                atomic_torch_save({"model": model.state_dict(), "epoch": epoch, "val_loss": best},
                                  args.output / "best.pt")
            else:
                epochs_without_improvement += 1
            history.append(row)
            (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
            atomic_torch_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                               "epoch": epoch, "val_loss": row["val_loss"],
                               "best_epoch": best_epoch, "best_val_loss": best},
                              args.output / "last.pt")
            run.update(last_epoch=epoch, best_epoch_so_far=best_epoch,
                       best_val_loss_so_far=best)
            (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
            print(json.dumps(row), flush=True)
            if patience is not None and epochs_without_improvement >= patience:
                stopped_early = True
                print(f"EARLY_STOP epoch={epoch} best_epoch={best_epoch} patience={patience}", flush=True)
                break
    except Exception as exc:
        run.update(status="failed", error=f"{type(exc).__name__}: {exc}", elapsed_seconds=time.monotonic()-start_time)
        (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
        raise

    checkpoint = torch.load(args.output / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"]); model.eval()
    targets, predictions, inputs, observed_masks, window_ids = [], [], [], [], []
    with torch.no_grad():
        for feature, target, observed, ids in loaders["test"]:
            feature, target, observed = feature.to(device), target.to(device), observed.to(device)
            prediction = predict(feature, observed)
            targets.append(target.cpu().numpy()); predictions.append(prediction.cpu().numpy())
            inputs.append(feature.cpu().numpy()); observed_masks.append(observed.cpu().numpy())
            window_ids.extend(ids)
    target, prediction, feature, observed = [np.concatenate(x) for x in [targets, predictions, inputs, observed_masks]]
    missing = ~observed
    missing_channels = np.flatnonzero(~observed[0, 0, :, 0]).tolist()
    sample_scores = np.sqrt(np.mean((prediction[:, 0, missing_channels] - target[:, 0, missing_channels]) ** 2, axis=(1, 2)))
    metrics = {
        "best_epoch": best_epoch, "best_val_loss": best,
        "model_global": pooled_metrics(prediction, target),
        "model_missing_only": pooled_metrics(prediction[missing], target[missing]),
        "official_batch_mean_global": official_batch_mean_metrics(
            prediction, target, config["batch_size"]),
        "official_batch_mean_missing_only": official_batch_mean_metrics(
            prediction, target, config["batch_size"], missing_channels),
        "zero_fill_global": pooled_metrics(feature, target),
        "zero_fill_missing_only": pooled_metrics(feature[missing], target[missing]),
        "spectral_missing_only": spectral_metrics(prediction[:, 0, missing_channels], target[:, 0, missing_channels]),
        "observed_values_preserved": bool(np.array_equal(prediction[observed], feature[observed])),
        "test_windows": len(target), "elapsed_seconds": time.monotonic() - start_time,
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    np.savez_compressed(args.output / "test_predictions.npz", input=feature, target=target,
                        prediction=prediction, observed=observed, window_id=np.asarray(window_ids))
    render(args.output, history, target, prediction, missing_channels, sample_scores)
    run.update(status="completed", best_epoch=best_epoch, stopped_early=stopped_early,
               elapsed_seconds=time.monotonic()-start_time)
    (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
