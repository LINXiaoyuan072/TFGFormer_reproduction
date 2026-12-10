"""Aggregate five runs, compare with Source Data, and render stage 4-6 figures."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
METRICS = [("MAE_g", "MAE (g)"), ("RMSE_g", "RMSE (g)"), ("RE_ratio", "RE ratio")]


def collect(root: Path):
    rows = []
    for path in root.rglob("metrics.json"):
        run_path = path.parent / "run.json"
        if not run_path.exists():
            continue
        run, metrics = json.loads(run_path.read_text()), json.loads(path.read_text())
        if run.get("status") != "completed":
            continue
        parts = path.relative_to(root).parts
        rows.append({"relative_run": str(path.parent.relative_to(root)), "parts": parts,
                     "run": run, "metrics": metrics})
    return rows


def paper_baseline_stats():
    source = json.loads((ROOT / "results/paper_source_hardanger_metrics.json").read_text())
    result = defaultdict(dict)
    for figure, metric in [("FigureS3", "MAE_g"), ("FigureS4", "RMSE_g"), ("Figure4", "RE_ratio")]:
        table = source[figure]; models = table[1][1:]; scenario = None; values = defaultdict(list)
        for row in table[2:]:
            if row[0] is not None: scenario = f"S{int(100*row[0])}"
            for model, value in zip(models, row[1:]): values[(scenario, model)].append(float(value))
        for (scenario, model), observations in values.items():
            result[(scenario, model)][metric + "_mean"] = float(np.mean(observations))
            result[(scenario, model)][metric + "_sample_std"] = float(np.std(observations, ddof=1))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path,
                        default=ROOT / "results/full_reproduction/hardanger/hardanger_paper_random")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "reports/full_reproduction")
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    runs = collect(args.root)
    paper = json.loads((ROOT / "results/paper_targets_hardanger.json").read_text())
    groups = defaultdict(list)
    for entry in runs:
        parts = entry["parts"]
        if len(parts) >= 3 and parts[0] in {"released_code_exact", "paper_text_strict"}:
            groups[(parts[0], parts[1])].append(entry)
    table = []
    for (protocol, scenario), entries in sorted(groups.items()):
        row = {"protocol": protocol, "scenario": scenario, "n": len(entries)}
        for key, _ in METRICS:
            values = np.asarray([x["metrics"]["model_global"][key] for x in entries])
            row[key + "_mean"] = float(values.mean())
            row[key + "_sample_std"] = float(values.std(ddof=1)) if len(values) > 1 else None
            target_key = "RE_mean" if key == "RE_ratio" else key + "_mean"
            row[key + "_paper"] = paper[scenario][target_key]
            row[key + "_ratio_to_paper"] = row[key + "_mean"] / row[key + "_paper"]
        table.append(row)
    if table:
        with (args.output / "hardanger_main_comparison.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
        (args.output / "hardanger_main_comparison.json").write_text(json.dumps(table, indent=2) + "\n")

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        scenarios = ["S25", "S50", "S75"]; x = np.arange(3); width = .25
        for axis, (metric, label) in zip(axes, METRICS):
            paper_values = [paper[s]["RE_mean" if metric == "RE_ratio" else metric + "_mean"] for s in scenarios]
            axis.bar(x - width, paper_values, width, label="Paper Source Data")
            for offset, protocol in enumerate(["released_code_exact", "paper_text_strict"]):
                values, errors = [], []
                for scenario in scenarios:
                    row = next((r for r in table if r["protocol"] == protocol and r["scenario"] == scenario), None)
                    values.append(row[metric + "_mean"] if row else np.nan)
                    errors.append(row[metric + "_sample_std"] or 0 if row else 0)
                axis.bar(x + offset * width, values, width, yerr=errors, label=protocol, capsize=3)
            axis.set(xticks=x, xticklabels=scenarios, ylabel=label, title=f"Global {label}")
            axis.grid(axis="y", alpha=.2)
        axes[0].legend(fontsize=8); fig.tight_layout()
        fig.savefig(args.output / "hardanger_main_vs_paper.png", dpi=200); plt.close(fig)

    ablation = defaultdict(list)
    for entry in runs:
        parts = entry["parts"]
        if len(parts) >= 4 and parts[0] == "ablations":
            ablation[parts[2]].append(entry["metrics"]["model_missing_only"]["RE_ratio"])
    if ablation:
        labels, values = zip(*sorted(ablation.items()))
        fig, axis = plt.subplots(figsize=(max(10, len(labels) * .7), 5))
        axis.boxplot(values, labels=labels, showmeans=True)
        axis.set(ylabel="Missing-only RE ratio", title="Hardanger S50 ablation and stability diagnostics")
        axis.tick_params(axis="x", rotation=55); axis.grid(axis="y", alpha=.2)
        fig.tight_layout(); fig.savefig(args.output / "hardanger_ablation_stability.png", dpi=200); plt.close(fig)
    baseline_groups = defaultdict(list)
    for entry in runs:
        parts = entry["parts"]
        if len(parts) >= 4 and parts[0] == "baselines":
            baseline_groups[(parts[1], parts[2])].append(entry)
    paper_models = paper_baseline_stats()
    baseline_table = []
    for (model, scenario), entries in sorted(baseline_groups.items()):
        row = {"model": model, "scenario": scenario, "n": len(entries)}
        for metric, _ in METRICS:
            values = np.asarray([x["metrics"]["model_global"][metric] for x in entries])
            row[metric + "_mean"] = float(values.mean())
            row[metric + "_sample_std"] = float(values.std(ddof=1)) if len(values)>1 else None
            row[metric + "_paper_mean"] = paper_models[(scenario, model)][metric + "_mean"]
            row[metric + "_ratio_to_paper"] = row[metric + "_mean"] / row[metric + "_paper_mean"]
        baseline_table.append(row)
    if baseline_table:
        with (args.output / "hardanger_baseline_comparison.csv").open("w", newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=list(baseline_table[0]));writer.writeheader();writer.writerows(baseline_table)
        models = ["DenseNet","DFCN","SwinIR","DilateFormer","PMTC"]
        fig, axes = plt.subplots(3, 3, figsize=(17, 13))
        for column, scenario in enumerate(["S25","S50","S75"]):
            for row_index, (metric,label) in enumerate(METRICS):
                axis=axes[row_index,column]; x=np.arange(len(models)); repro=[]; error=[]; targets=[]
                for model in models:
                    row=next((r for r in baseline_table if r["model"]==model and r["scenario"]==scenario),None)
                    repro.append(row[metric+"_mean"] if row else np.nan); error.append((row[metric+"_sample_std"] or 0) if row else 0)
                    targets.append(paper_models[(scenario,model)][metric+"_mean"])
                axis.bar(x-.18,targets,.36,label="Paper");axis.bar(x+.18,repro,.36,yerr=error,label="Reproduction",capsize=2)
                axis.set(xticks=x,xticklabels=models,rotation=35,ha="right",ylabel=label,title=f"{scenario} {label}")
                axis.grid(axis="y",alpha=.2)
        axes[0,0].legend();fig.tight_layout();fig.savefig(args.output/"hardanger_five_baselines_vs_paper.png",dpi=200);plt.close(fig)
    summary = {"completed_runs": len(runs), "main_groups": {f"{a}/{b}": len(v) for (a,b),v in groups.items()},
               "ablation_groups": {k: len(v) for k,v in ablation.items()},
               "baseline_groups": {f"{a}/{b}":len(v) for (a,b),v in baseline_groups.items()}}
    (args.output / "aggregation_status.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
