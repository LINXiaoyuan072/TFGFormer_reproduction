"""Create an auditable paper-vs-run configuration table for the completed S25 run."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/course_reproduction/S25_paper_comparison"
RUN = ROOT / "results/course_reproduction/hardanger_full/TFGFormer/S25/seed_0_resume_epoch58_v2"
FONT_PATH = Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf")


def wrap(value: object, width: int) -> str:
    return "\n".join(textwrap.wrap(str(value), width=width, break_long_words=False,
                                    break_on_hyphens=False))


def main() -> None:
    run = json.loads((RUN / "run.json").read_text())
    metrics = json.loads((RUN / "metrics.json").read_text())
    cfg = run["config"]
    resolved = run["resolved"]
    args = run["arguments"]
    env = run["environment"]
    splits = run["split_counts"]
    elapsed_h = run["elapsed_seconds"] / 3600

    rows = [
        ("模型", "网络实现", "TFGFormer", "作者发布的完整 TFGFormer 源码", "一致"),
        ("模型", "输入张量", "(B, 1, 16, 1024)", "(B, 1, 16, 1024)", "一致"),
        ("模型", "主体规模", "6 个 TFGTBlock；隐特征 32", "6 个 TFGTBlock；隐特征 32", "一致"),
        ("模型", "参数量", "正文约 1.8M；补充表另报 0.8737M", f"实测 {run['parameter_count']:,}（1.806M）", "部分/待核实"),
        ("训练", "优化器", "Adam，betas=(0.9, 0.999)", f"{cfg['optimizer']}，betas={tuple(cfg['adam_betas'])}", "一致"),
        ("训练", "Batch size", "16", str(cfg["batch_size"]), "一致"),
        ("训练", "训练轮数", "200 epochs", f"完成至 epoch {run['last_epoch']}；最佳 epoch {metrics['best_epoch']}", "一致"),
        ("训练", "学习率", "0.01（论文正文）", str(resolved["learning_rate"]), "不一致"),
        ("训练", "联合损失权重", "时域 1.0；频域 0.5", f"时域 {resolved['spatial_weight']}; 频域 {resolved['frequency_weight']}", "不一致"),
        ("训练", "梯度裁剪", "未报告", "未使用", "论文未说明"),
        ("训练", "独立重复", "5 次独立运行，报告均值±标准差", f"1 次：seed={args['seed']}", "不一致"),
        ("训练", "随机性处理", "具体 seed 与每轮重播种未公开", "初始化 seed=0；每个 epoch 重设 seed=42", "部分/待核实"),
        ("训练", "续训方式", "未报告中断续训；按 200 轮完整训练理解", "epoch 58 warm-start；仅恢复权重，未恢复优化器状态", "不一致"),
        ("训练", "模型选择", "最低验证损失 checkpoint", f"最低验证损失；best epoch={metrics['best_epoch']}", "一致"),
        ("训练", "训练耗时/硬件", "未公开可直接对齐的耗时", f"{elapsed_h:.2f} h；NVIDIA L20", "不可比较"),
        ("数据", "数据范围", "官方 MidFreq；精确月份/文件清单未公开", "全库候选：97,287 个有效窗口", "无法逐样本核实"),
        ("数据", "预处理", "Z 向，10 Hz；去前 867 点；1024 点无重叠切窗；不额外滤波/归一化", "相同；含 NaN/Inf 的窗口丢弃", "基本一致"),
        ("数据", "数据划分", "全部窗口随机 7:2:1；划分 seed/清单未公开",
         f"随机 7:2:1，seed=42；{splits['train']}/{splits['val']}/{splits['test']}", "方法一致/清单未知"),
        ("数据", "S25 缺失通道", "2、8、11、13（4/16 整通道缺失）", "2、8、11、13（4/16 整通道缺失）", "一致"),
        ("数据", "Mask 实现", "显式二值 mask 描述", "发布代码语义：由 x==0 隐式推断", "实现不一致"),
        ("验证", "验证集处理", "正文未明确 drop_last；严格复现应使用完整验证集", "shuffle=True，drop_last=True", "部分/待核实"),
        ("评估", "指标口径", "完整重建矩阵；逐 batch 平均的 MAE/RMSE/RE", "official-style batch-mean global", "一致"),
        ("环境", "软件环境", "Python 3.10；PyTorch 2.3.0", f"Python {env['python'].split()[0]}; PyTorch {env['torch']}", "一致"),
    ]

    REPORT.mkdir(parents=True, exist_ok=True)
    csv_path = REPORT / "05_S25_training_config_vs_paper.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["类别", "对比项", "论文/补充材料", "本次完整 S25 运行", "结论"])
        writer.writerows(rows)

    # DejaVu supplies Latin/numbers while Droid supplies CJK glyphs.
    # A family fallback list avoids either half of a bilingual cell becoming blank.
    families = ["DejaVu Sans", "Droid Sans Fallback"] if FONT_PATH.exists() else ["DejaVu Sans"]
    font = FontProperties(family=families)
    font_bold = FontProperties(family=families, weight="bold")
    colors = {
        "一致": "#D9EAD3", "基本一致": "#D9EAD3",
        "不一致": "#F4CCCC", "实现不一致": "#F4CCCC",
        "部分/待核实": "#FFF2CC", "论文未说明": "#FFF2CC",
        "方法一致/清单未知": "#FFF2CC", "无法逐样本核实": "#FFF2CC",
        "不可比较": "#E7E6E6",
    }
    category_colors = {"模型": "#DCE6F1", "训练": "#E2F0D9", "数据": "#FCE4D6",
                       "验证": "#E4DFEC", "评估": "#DDEBF7", "环境": "#EDEDED"}

    fig = plt.figure(figsize=(18, 14.5), facecolor="white")
    ax = fig.add_axes([0.025, 0.10, 0.95, 0.80])
    ax.axis("off")
    headers = ["类别", "对比项", "论文 / 补充材料", "本次完整 S25 运行", "结论"]
    table_data = [[wrap(a, 8), wrap(b, 16), wrap(c, 33), wrap(d, 37), wrap(e, 12)]
                  for a, b, c, d, e in rows]
    table = ax.table(cellText=table_data, colLabels=headers, cellLoc="left", colLoc="center",
                     colWidths=[0.065, 0.13, 0.285, 0.36, 0.14], loc="upper left", bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(8.3)
    table.scale(1, 1.42)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#B7B7B7")
        cell.set_linewidth(0.65)
        cell.get_text().set_fontproperties(font)
        cell.PAD = 0.055
        if row == 0:
            cell.set_facecolor("#1F4E78")
            cell.get_text().set_color("white")
            cell.get_text().set_fontproperties(font_bold)
            cell.set_linewidth(0.9)
        else:
            category, _, _, _, verdict = rows[row - 1]
            if col == 0:
                cell.set_facecolor(category_colors.get(category, "#F2F2F2"))
                cell.get_text().set_fontproperties(font_bold)
                cell.get_text().set_ha("center")
            elif col == 4:
                cell.set_facecolor(colors.get(verdict, "white"))
                cell.get_text().set_fontproperties(font_bold)
                cell.get_text().set_ha("center")
            elif row % 2 == 0:
                cell.set_facecolor("#FAFAFA")

    fig.text(0.5, 0.965, "Hardanger Bridge S25：本次完整训练配置与原论文对比",
             ha="center", va="top", fontsize=20, fontproperties=font_bold, color="#17365D")
    fig.text(0.5, 0.925,
             "当前运行：released_code_exact · TFGFormer · seed 0 · 200 epochs · best epoch 195",
             ha="center", va="top", fontsize=11.5, fontproperties=font, color="#404040")
    fig.text(0.5, 0.075,
             "关键结论：模型、batch 和训练轮数一致；但 lr、频域权重、重复次数、mask/验证语义及续训轨迹并未与论文正文完全一致。",
             ha="center", fontsize=10.5, fontproperties=font_bold, color="#9C0006")
    fig.text(0.5, 0.047,
             "因此该结果应称为“全库候选数据上的发布代码协议单次完整运行”，不能称为论文五次实验的逐项精确复现。",
             ha="center", fontsize=10.2, fontproperties=font, color="#404040")
    legend = [Patch(facecolor="#D9EAD3", edgecolor="#B7B7B7", label="一致/基本一致"),
              Patch(facecolor="#F4CCCC", edgecolor="#B7B7B7", label="明确不一致"),
              Patch(facecolor="#FFF2CC", edgecolor="#B7B7B7", label="部分一致或论文未公开"),
              Patch(facecolor="#E7E6E6", edgecolor="#B7B7B7", label="不可比较")]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.012), ncol=4,
               frameon=False, prop=font)

    png = REPORT / "05_S25_training_config_vs_paper.png"
    pdf = REPORT / "05_S25_training_config_vs_paper.pdf"
    fig.savefig(png, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(png)
    print(pdf)
    print(csv_path)


if __name__ == "__main__":
    main()
