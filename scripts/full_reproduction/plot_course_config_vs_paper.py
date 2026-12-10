"""Plot the one-day course matrix configuration against the paper protocol."""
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
REPORT = ROOT / "reports/course_one_day_20261202"
CONFIG = ROOT / "configs/protocols/course_one_day.json"
DATASET = ROOT / "data/processed/hardanger_course_one_day/manifest.json"
MANIFEST = REPORT / "manifest.json"
SAMPLE_RUN = ROOT / "results/course_one_day_20261202/TFGFormer/S25/seed_0/run.json"


def wrapped(value: object, width: int) -> str:
    return "\n".join(textwrap.wrap(str(value), width=width, break_long_words=False,
                                    break_on_hyphens=False))


def main() -> None:
    cfg = json.loads(CONFIG.read_text())
    dataset = json.loads(DATASET.read_text())
    manifest = json.loads(MANIFEST.read_text())
    run = json.loads(SAMPLE_RUN.read_text())
    env = run["environment"]
    counts = dataset["requested_counts"]
    train_months = dataset["selection_stats"]["train"]["months"]
    val_months = dataset["selection_stats"]["val"]["months"]
    test_months = dataset["selection_stats"]["test"]["months"]

    rows = [
        ("范围", "研究数据集", "Hardanger Bridge + Canton Tower", "仅 Hardanger Bridge", "缩减"),
        ("范围", "比较模型", "TFGFormer + 5 个基线", "TFGFormer、DilateFormer + 2 个 Transformer 消融", "不完整对应"),
        ("范围", "实验矩阵", "Hardanger 三档缺失率；每项 5 次", "18 次主实验 + 6 次 S75 消融 = 24 次", "课程精简方案"),
        ("范围", "完成情况", "论文报告完整矩阵", f"{manifest['completed_runs']} 次全部完成", "已完成"),
        ("模型", "TFGFormer 实现", "论文提出的完整 TFGFormer", "作者发布的完整 TFGFormer 源码", "一致"),
        ("模型", "输入与主体规模", "(B,1,16,1024)；6 个 TFGTBlock；隐特征 32", "相同；参数量实测 1,805,741", "一致"),
        ("数据", "数据规模", "精确窗口数、月份和文件清单未公开",
         f"固定 7,000 窗：{counts['train']}/{counts['val']}/{counts['test']}", "无法逐样本核实"),
        ("数据", "月份覆盖", "精确月份未公开", f"train/val/test 覆盖 {train_months}/{val_months}/{test_months} 个月", "无法核实"),
        ("数据", "预处理", "Z 向，10 Hz；去前 867 点；1024 点无重叠；不额外滤波/归一化",
         "相同；从全库候选固定抽取", "基本一致"),
        ("数据", "划分", "全部窗口随机 7:2:1；seed/manifest 未公开",
         "先继承全库 7:2:1 split，再定额抽取 4000/1000/2000；selection seed=20261202", "比例不一致"),
        ("数据", "缺失场景", "S25/S50/S75；固定整通道 mask", "相同通道 mask；消融只运行 S75", "主实验一致"),
        ("训练", "优化器与 batch", "Adam，betas=(0.9,0.999)；batch=16", "相同", "一致"),
        ("训练", "最大训练轮数", "200 epochs", f"{cfg['epochs']} epochs", "不一致"),
        ("训练", "早停", "未报告 patience；按 200 轮训练", f"patience={cfg['early_stopping_patience']}", "不一致"),
        ("训练", "学习率", "0.01（论文正文）", str(cfg["learning_rate"]), "不一致"),
        ("训练", "联合损失权重", "时域 1.0；频域 0.5", f"时域 {cfg['spatial_weight']}; 频域 {cfg['frequency_weight']}", "不一致"),
        ("训练", "独立重复", "5 次独立运行", f"3 次：seeds={cfg['seeds']}", "不一致"),
        ("训练", "每轮随机性", "每轮是否重播种未公开", "每个 epoch 重设 seed=42", "论文未说明"),
        ("训练", "梯度裁剪", "未报告", "未使用", "论文未说明"),
        ("验证", "验证集处理", "正文未明确；严格协议应评估完整验证集",
         f"shuffle={cfg['validation_shuffle']}；drop_last={cfg['validation_drop_last']}", "合理但待核实"),
        ("验证", "模型选择", "最低验证损失 checkpoint", "最低验证损失 checkpoint；最多 100 轮", "基本一致"),
        ("实现", "缺失位置识别", "显式二值 mask 描述", "发布语义：由 x==0 隐式推断", "实现不一致"),
        ("评估", "统计报告", "5 次均值±样本标准差", "3 次均值±样本标准差", "统计预算不同"),
        ("评估", "论文对比口径", "完整重建矩阵 MAE/RMSE/RE", "official-style batch-mean global；另报 missing-only", "一致并扩展"),
        ("环境", "软件与硬件", "Python 3.10；PyTorch 2.3.0；论文硬件不作同速比较",
         f"Python {env['python'].split()[0]}；PyTorch {env['torch']}；双 NVIDIA L20", "软件一致"),
    ]

    csv_path = REPORT / "V15_course_config_vs_paper.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["类别", "对比项", "论文/补充材料", "一天课程复现实验", "结论"])
        writer.writerows(rows)

    families = ["DejaVu Sans", "Droid Sans Fallback"]
    font = FontProperties(family=families)
    bold = FontProperties(family=families, weight="bold")
    verdict_colors = {
        "一致": "#D9EAD3", "基本一致": "#D9EAD3", "主实验一致": "#D9EAD3",
        "基本一致": "#D9EAD3", "一致并扩展": "#D9EAD3", "软件一致": "#D9EAD3", "已完成": "#D9EAD3",
        "不一致": "#F4CCCC", "比例不一致": "#F4CCCC", "实现不一致": "#F4CCCC",
        "统计预算不同": "#F4CCCC", "缩减": "#F4CCCC", "不完整对应": "#F4CCCC",
        "课程精简方案": "#FFF2CC", "无法逐样本核实": "#FFF2CC", "无法核实": "#FFF2CC",
        "论文未说明": "#FFF2CC", "合理但待核实": "#FFF2CC",
    }
    category_colors = {"范围": "#E2F0D9", "模型": "#DCE6F1", "数据": "#FCE4D6",
                       "训练": "#E2F0D9", "验证": "#E4DFEC", "实现": "#FFF2CC",
                       "评估": "#DDEBF7", "环境": "#EDEDED"}

    fig = plt.figure(figsize=(18, 15.3), facecolor="white")
    ax = fig.add_axes([0.025, 0.10, 0.95, 0.81])
    ax.axis("off")
    headers = ["类别", "对比项", "论文 / 补充材料", "一天课程复现实验", "结论"]
    cells = [[wrapped(a, 8), wrapped(b, 16), wrapped(c, 35), wrapped(d, 38), wrapped(e, 13)]
             for a, b, c, d, e in rows]
    table = ax.table(cellText=cells, colLabels=headers, cellLoc="left", colLoc="center",
                     colWidths=[0.065, 0.13, 0.29, 0.365, 0.13], loc="upper left", bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(8.0)
    table.scale(1, 1.38)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#B7B7B7")
        cell.set_linewidth(0.65)
        cell.get_text().set_fontproperties(font)
        cell.PAD = 0.052
        if row == 0:
            cell.set_facecolor("#1F4E78")
            cell.get_text().set_color("white")
            cell.get_text().set_fontproperties(bold)
            cell.set_linewidth(0.9)
        else:
            category, _, _, _, verdict = rows[row - 1]
            if col == 0:
                cell.set_facecolor(category_colors.get(category, "#F2F2F2"))
                cell.get_text().set_fontproperties(bold)
                cell.get_text().set_ha("center")
            elif col == 4:
                cell.set_facecolor(verdict_colors.get(verdict, "#FFF2CC"))
                cell.get_text().set_fontproperties(bold)
                cell.get_text().set_ha("center")
            elif row % 2 == 0:
                cell.set_facecolor("#FAFAFA")

    fig.text(0.5, 0.968, "Hardanger Bridge 一天课程复现实验：配置与原论文对比",
             ha="center", va="top", fontsize=20, fontproperties=bold, color="#17365D")
    fig.text(0.5, 0.932,
             "24 runs completed · 4,000/1,000/2,000 windows · 3 seeds · max 100 epochs · early stopping patience 30",
             ha="center", va="top", fontsize=11.2, fontproperties=font, color="#404040")
    fig.text(0.5, 0.074,
             "关键结论：该方案适合在一天内验证模型趋势与 Transformer 消融，但训练预算、数据比例和统计重复数均小于论文。",
             ha="center", fontsize=10.5, fontproperties=bold, color="#9C0006")
    fig.text(0.5, 0.048,
             "可表述为“固定跨月子集上的课程级受控复现”，不能表述为 Hardanger 全库 200 epoch、五次重复的完整论文复现。",
             ha="center", fontsize=10.2, fontproperties=font, color="#404040")
    legend = [Patch(facecolor="#D9EAD3", edgecolor="#B7B7B7", label="一致/基本一致"),
              Patch(facecolor="#F4CCCC", edgecolor="#B7B7B7", label="明确不一致或缩减"),
              Patch(facecolor="#FFF2CC", edgecolor="#B7B7B7", label="论文未公开/课程方案")]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.012), ncol=3,
               frameon=False, prop=font)

    png = REPORT / "V15_course_config_vs_paper.png"
    pdf = REPORT / "V15_course_config_vs_paper.pdf"
    fig.savefig(png, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(png)
    print(pdf)
    print(csv_path)


if __name__ == "__main__":
    main()
