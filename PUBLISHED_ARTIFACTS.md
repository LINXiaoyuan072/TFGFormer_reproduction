# 已发布复现材料清单

## 1. Hardanger 全库 S25 单次实验

- 报告：`reports/course_reproduction/S25_paper_comparison/`
- 最佳权重：`checkpoints/full_S25/best.pt`
- 运行记录：`published_results/full_S25/`
- 训练轮数：200 epochs
- 最佳轮次：epoch 195
- 最佳验证损失：`4.067584226459019e-08`
- 权重约 7.43 MB，仅包含模型状态、最佳轮次和验证损失。

此实验为单次运行。论文结果来自 5 次独立重复，因此图中的数值比较用于验证量级和趋势，不用于声称显著优于论文。

## 2. 一天计划 24 次实验

权重和运行记录使用相同的目录层级：

```text
checkpoints/course_one_day_20261202/<model>/<scenario>/seed_<n>/best.pt
published_results/course_one_day_20261202/<model>/<scenario>/seed_<n>/
```

实验数量如下：

| 模型 | 场景 | Seeds | 数量 |
|---|---|---:|---:|
| TFGFormer | S25、S50、S75 | 0、1、2 | 9 |
| DilateFormer | S25、S50、S75 | 0、1、2 | 9 |
| standard_mha | S75 | 0、1、2 | 3 |
| without_msdf | S75 | 0、1、2 | 3 |
| 合计 |  |  | 24 |

报告目录 `reports/course_one_day_20261202/` 包含 V1–V16 图表、PDF、CSV、JSON、均值±标准差、训练效率、频谱保真和四模型重建画廊。

## 3. 文件用途

- `best.pt`：验证损失最低的模型，用于推理和结果复核。
- `metrics.json`：测试集指标和评估口径。
- `history.json`：逐 epoch 训练与验证损失。
- `run.json`：模型、数据、超参数、硬件和训练状态。
- `reports/`：由上述正式实验生成的汇总图表和结果说明。

未上传的内容包括原始/处理后数据、`test_predictions.npz`、`last.pt`、优化器状态、虚拟环境、缓存和 smoke/incomplete 实验。

## 4. 数据划分与审计证据

为保证删除本地大型数据后仍能复核实验，仓库还保存：

- `data-provenance/splits/hardanger_paper_random/`：全库 S25 实验的精确 7:2:1 窗口划分、mask、预处理和统计信息。
- `data-provenance/splits/hardanger_course_one_day/`：一天计划 24 次实验使用的 4000/1000/2000 窗口清单。
- `data-provenance/full_library_audit/`：全月归档与记录审计，但不包含 4.9 GB HDF5 窗口缓存。
- `data-provenance/download_records/`：58 个公开压缩包的来源、大小和 SHA-256 校验记录。

这些清单不包含实际振动数组；原始数据仍需从官方来源下载。

## 5. 权重加载示例

权重文件是 PyTorch checkpoint 字典，模型状态位于 `model` 字段：

```python
checkpoint = torch.load(checkpoint_path, map_location="cpu")
model.load_state_dict(checkpoint["model"])
model.eval()
```

加载时必须使用与该运行 `run.json` 一致的模型变体和输入配置。TFGFormer、DilateFormer、standard_mha 与 without_msdf 的权重不能互换加载。
