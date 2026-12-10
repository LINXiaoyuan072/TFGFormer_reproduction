# Hardanger Bridge Transformer 课程复现实验

本实验只覆盖 Hardanger Bridge，不外推 Canton Tower。核心矩阵采用完整的 97,287 个窗口、官方随机划分和官方缺失通道掩码。

## 固定配置

- TFGFormer：作者发布实现，6 个 TFGTBlock，32 维特征。
- 输入：`(B, 1, 16, 1024)`；采样率 10 Hz。
- 优化器：Adam，`lr=0.001`，`betas=(0.9, 0.999)`。
- Batch size：16；训练 200 epoch；时域/频域损失权重均为 1。
- 验证集：`shuffle=True, drop_last=True`；按最低验证损失保存最佳模型。
- 独立重复：seed 0、1、2。随机种子在模型初始化前固定；为保持官方行为，每个 epoch 仍执行 seed 42 重置。
- 指标同时保存全集池化口径和作者式逐 batch 平均口径；课程主表使用后者。

## 当前实际执行范围

按后续要求，当前只保留一个完整数据训练：TFGFormer、S25、seed 0、200 epoch。原 24 次矩阵调度已经停止，不会在本次训练结束后继续提交任务。

## 原计划的 24 个核心训练（当前不执行）

- E1：TFGFormer × S25/S50/S75 × 3 seeds，共 9 次。
- E2：DilateFormer × S25/S50/S75 × 3 seeds，共 9 次。
- E3：用标准多头自注意力替换 MSDF，S75 × 3 seeds，共 3 次。
- E4：移除 MSDF Transformer 分支，S75 × 3 seeds，共 3 次。
- E5：从 E1/E2 的 S75 测试预测生成波形、频谱和散点对比。

## 位置

- 冻结协议：`configs/protocols/released_code_exact.json`
- 数据：`data/processed/hardanger_paper_random/`
- 训练器：`scripts/full_reproduction/train_hardanger_full.py`
- 双 GPU 调度器：`scripts/full_reproduction/run_course_matrix.py`
- 自动监控：`scripts/full_reproduction/monitor_course_matrix.py`
- V1–V7 绘图：`scripts/full_reproduction/plot_course_results.py`
- 训练结果：`results/course_reproduction/hardanger_full/`
- 实时状态：`results/course_reproduction/course_matrix_status.json`
- 最终图片：`reports/course_reproduction/`

完整库单个 TFGFormer epoch 实测约 17–18 分钟，因此 200 epoch 单次约 57–60 小时。24 次训练在两张 L20 上预计需要数周，而不是原计划表中的一周；实际时间还取决于 DilateFormer 和标准注意力消融的速度。
