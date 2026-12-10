"""Create a one-row-per-run table for the completed 24-run course matrix."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results/course_one_day_20261202"
REPORT = ROOT / "reports/course_one_day_20261202"

ORDER = {"TFGFormer": 0, "DilateFormer": 1, "standard_mha": 2, "without_msdf": 3}
DISPLAY = {
    "TFGFormer": "TFGFormer (MSDF)",
    "DilateFormer": "DilateFormer",
    "standard_mha": "Standard MHA",
    "without_msdf": "No Transformer",
}
ROLE = {"TFGFormer": "主实验", "DilateFormer": "主实验",
        "standard_mha": "消融 A", "without_msdf": "消融 B"}
ROW_COLORS = {"TFGFormer": "#FCE4D6", "DilateFormer": "#DDEBF7",
              "standard_mha": "#FFF2CC", "without_msdf": "#E4DFEC"}


def main() -> None:
    records = []
    for path in RUNS.glob("*/*/seed_[0-9]"):
        run_path, metrics_path = path / "run.json", path / "metrics.json"
        if not run_path.exists() or not metrics_path.exists():
            continue
        run = json.loads(run_path.read_text())
        metrics = json.loads(metrics_path.read_text())
        model, scenario, seed_name = path.parts[-3:]
        global_metrics = metrics["official_batch_mean_global"]
        start = int(run["resolved"].get("start_epoch", 0))
        last = int(run["last_epoch"])
        best = int(metrics["best_epoch"])
        resumed = start > 0
        epoch_text = f"{start}→{last}/{best}†" if resumed else f"{last}/{best}"
        stopped = bool(run.get("stopped_early", False))
        status = "完成（早停）" if stopped else "完成"
        records.append({
            "model_key": model,
            "role": ROLE[model],
            "model": DISPLAY[model],
            "scenario": scenario,
            "seed": int(seed_name.split("_")[-1]),
            "epochs_executed_best": epoch_text,
            "mae_mg": global_metrics["MAE_g"] * 1000,
            "rmse_mg": global_metrics["RMSE_g"] * 1000,
            "re": global_metrics["RE_ratio"],
            "r2": global_metrics["R2_flattened"],
            "elapsed_min": run["elapsed_seconds"] / 60,
            "status": status,
            "resumed": resumed,
        })
    records.sort(key=lambda x: (ORDER[x["model_key"]], int(x["scenario"][1:]), x["seed"]))
    if len(records) != 24:
        raise RuntimeError(f"Expected 24 complete run records, found {len(records)}")

    csv_path = REPORT / "V16_24_training_run_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        fields = ["编号", "类型", "模型", "缺失率", "seed", "执行epoch/最佳epoch",
                  "MAE_g", "RMSE_g", "RE_ratio", "R2", "记录耗时_min", "状态", "是否续训"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for number, item in enumerate(records, 1):
            writer.writerow({
                "编号": number, "类型": item["role"], "模型": item["model"],
                "缺失率": item["scenario"], "seed": item["seed"],
                "执行epoch/最佳epoch": item["epochs_executed_best"],
                "MAE_g": item["mae_mg"] / 1000, "RMSE_g": item["rmse_mg"] / 1000,
                "RE_ratio": item["re"], "R2": item["r2"],
                "记录耗时_min": item["elapsed_min"], "状态": item["status"],
                "是否续训": item["resumed"],
            })

    headers = ["编号", "类型", "模型/结构", "缺失率", "Seed", "执行/最佳\nepoch",
               "MAE\n(10⁻³ g)", "RMSE\n(10⁻³ g)", "RE ratio", "R²", "记录耗时\n(min)", "状态"]
    table_rows = []
    for number, item in enumerate(records, 1):
        table_rows.append([
            str(number), item["role"], item["model"], item["scenario"], str(item["seed"]),
            item["epochs_executed_best"], f"{item['mae_mg']:.4f}", f"{item['rmse_mg']:.4f}",
            f"{item['re']:.5f}", f"{item['r2']:.6f}", f"{item['elapsed_min']:.1f}", item["status"],
        ])

    families = ["DejaVu Sans", "Droid Sans Fallback"]
    font = FontProperties(family=families)
    bold = FontProperties(family=families, weight="bold")
    fig = plt.figure(figsize=(20, 14.2), facecolor="white")
    ax = fig.add_axes([0.018, 0.115, 0.964, 0.79])
    ax.axis("off")
    table = ax.table(cellText=table_rows, colLabels=headers, cellLoc="center", colLoc="center",
                     colWidths=[0.035, 0.060, 0.145, 0.055, 0.045, 0.085,
                                0.085, 0.085, 0.080, 0.085, 0.075, 0.085],
                     loc="upper left", bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(8.4)
    table.scale(1, 1.44)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#B7B7B7")
        cell.set_linewidth(0.65)
        cell.PAD = 0.045
        cell.get_text().set_fontproperties(font)
        if row == 0:
            cell.set_facecolor("#1F4E78")
            cell.get_text().set_color("white")
            cell.get_text().set_fontproperties(bold)
            cell.set_linewidth(0.9)
        else:
            item = records[row - 1]
            base = ROW_COLORS[item["model_key"]]
            cell.set_facecolor(base if row % 2 else "#FAFAFA")
            if col in {1, 2}:
                cell.set_facecolor(base)
                cell.get_text().set_fontproperties(bold if col == 2 else font)
            if col == 11:
                cell.set_facecolor("#D9EAD3")
                cell.get_text().set_fontproperties(bold)

    fig.text(0.5, 0.968, "Hardanger Bridge 一天计划：24 次训练逐次结果表",
             ha="center", va="top", fontsize=21, fontproperties=bold, color="#17365D")
    fig.text(0.5, 0.932,
             "所有指标均来自各自最低验证损失 checkpoint 在固定 2,000 窗口测试集上的 official-style batch-mean global 结果",
             ha="center", va="top", fontsize=11.2, fontproperties=font, color="#404040")
    fig.text(0.035, 0.087,
             "说明：执行/最佳 epoch = 实际结束轮次 / 最佳 checkpoint 轮次；DilateFormer 的 S25-seed1 与 S75-seed1 触发 patience=30 早停。",
             ha="left", fontsize=9.5, fontproperties=font, color="#404040")
    fig.text(0.035, 0.062,
             "† TFGFormer S75 seed0/seed1 分别从 epoch 55/45 续训；表中耗时仅为最终续训目录记录的时长，不含中断前阶段，不能用于完整耗时横向比较。",
             ha="left", fontsize=9.5, fontproperties=font, color="#9C0006")
    fig.text(0.035, 0.037,
             "MAE/RMSE 已乘 10³ 便于阅读；CSV 中保留原始 g 单位。RE、MAE、RMSE 越小越好，R² 越接近 1 越好。",
             ha="left", fontsize=9.5, fontproperties=font, color="#404040")
    legend = [Patch(facecolor=ROW_COLORS[k], edgecolor="#B7B7B7", label=DISPLAY[k])
              for k in ["TFGFormer", "DilateFormer", "standard_mha", "without_msdf"]]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=4,
               frameon=False, prop=font)

    png = REPORT / "V16_24_training_run_table.png"
    pdf = REPORT / "V16_24_training_run_table.pdf"
    fig.savefig(png, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(png)
    print(pdf)
    print(csv_path)


if __name__ == "__main__":
    main()
