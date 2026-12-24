# ETP-R1 基准评估

2026-12-23 至 2026-12-24，在 R2R-CE Val-Unseen 对比官方 DAgger SFT 和 GRPO RFT 权重，并复核单卡与双卡评估的差异。这里保存 ETP-R1 的原版评估记录。新一轮的主基线见 [ETPNav 基准](etpnav-baseline.md)。

## 本地复现结果

| 权重 | 评估配置 | 成功指令 | SR ↑ | SPL ↑ | OSR ↑ | NE ↓（m） | TL（m） | nDTW ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SFT `ckpt.iter25000.pth` | 单卡 × 8 环境 | 1141 / 1839 | 62.0446 | 53.1177 | 67.2104 | 4.1278 | 13.3462 | 64.1946 |
| SFT `ckpt.iter25000.pth` | 双卡 × 每卡 8 环境 | 1141 / 1839 | 62.0446 | 53.1843 | 67.2648 | 4.1414 | 13.3462 | 64.1756 |
| RFT `ckpt.iter270.pth` | 单卡 × 8 环境 | 1185 / 1839 | 64.4372 | 54.8853 | 70.2556 | 4.0068 | 12.8470 | 65.4549 |
| RFT `ckpt.iter270.pth` | 双卡 × 每卡 8 环境 | 1186 / 1839 | 64.4916 | 54.9109 | 70.3100 | 4.0064 | 12.8913 | 65.4308 |

SR、SPL、OSR、nDTW 以百分数表示。每组在 R2R-CE v1.3 XLM-R 的 11 个未见场景中评估 1,839 条指令，覆盖 613 条独立参考路线，每条指令运行一次。所有权重固定，训练样本数和更新步数均为 0。基准使用原版候选、STOP 和底层控制，未挂接 EdgeGeo 模块。

- 上游版本为 ETP-R1 `1570c82c1a6acde9d7d55ad8b9d3f02682152b1f`，使用 `run_r2r/iter_train.yaml`，种子 100，允许滑动，最多 15 次高层决策，成功阈值 3 m。
- 本地 GPU 为 RTX 6000 Ada。SFT 单卡在 103 上运行，RFT 单卡在 102 和 103 上得到逐条一致的结果。双卡由 103 和 102 各提供一张卡，分片为 920 和 919 条指令。同一双卡协议下，更换的模型输入只有评估权重。
- 双卡实验 ID 为 `r1_pair_20261224_1644`，SFT 和 RFT 分别对应 `r1_sft_full_1644` 和 `r1_rft_full_1644`。原始逐条结果与权重核验日志保存在本地实验归档 `artifacts/r1_pair_20261224_1644/`。

## 逐条配对结果

| 比较 | 救回 | 带错 | 净增成功 | ΔSR（百分点） | ΔSPL（百分点） |
| --- | ---: | ---: | ---: | ---: | ---: |
| SFT 双卡减单卡 | 2 | 2 | 0 | +0.000 | +0.067 |
| RFT 双卡减单卡 | 2 | 1 | +1 | +0.054 | +0.026 |
| 双卡 RFT 减双卡 SFT | 133 | 88 | +45 | +2.447 | +1.727 |

同一双卡协议下，强化后两项指标均提高。按 613 条参考路线进行 10,000 次配对重采样，SR 差的 95% 区间为 [+0.707, +4.134] 个百分点，SPL 差为 [+0.223, +3.215] 个百分点。单卡与双卡的差异远小于本地 RFT 与论文报告值的差距。卡数变化同时改变总并发与分片，结论适用于这次单卡和双卡推理。

## 官方来源与权重核验

论文在同一划分报告 DAgger 的 SR 63%、SPL 54%、OSR 69%、NE 4.11 m（表 I），GRPO 的 SR 65.36%、SPL 55.82%（表 III）、OSR 72%、NE 3.94 m（表 I）。本地双卡 RFT 的 SR 和 SPL 分别低 0.87 和 0.91 个百分点。[ETP-R1 论文](https://arxiv.org/pdf/2512.20940#page=6)

作者 README 记录训练服务器使用 4 张 NVIDIA RTX A6000。公开 R2R-CE RFT 评估脚本配置 4 卡、每卡 8 环境。作者未单独报告论文评估实际使用的显卡型号，本地四卡评估还未运行。[官方 README](https://github.com/Cepillar/ETP-R1/blob/main/README.md#L27) · [官方评估脚本](https://github.com/Cepillar/ETP-R1/blob/1570c82c1a6acde9d7d55ad8b9d3f02682152b1f/run_r2r/main_server.bash#L73-L84)

双卡两台主机实际使用的文件均与官方 ZIP 内原文件逐一核对 SHA-256。ZIP 本身先按 Hugging Face 的 LFS 校验值验证。完整文件清单可用于复跑前检查。[官方发布包](https://huggingface.co/datasets/cepillarskeira/ETP-R1-extra-files/tree/main) · [仓库校验清单](../configs/releases/etp_r1_r2r.sha256)

| 文件 | SHA-256 |
| --- | --- |
| 官方 `extra_files.zip` | `f3de48e9184eeff380b4fdc83769131a358e6b7e0ea37e057f4d431cfb027fa0` |
| SFT `ckpt.iter25000.pth` | `b7a86a80451feced4a71f1e6c620b643ffa48851e482b1157452086cd91ed098` |
| RFT `ckpt.iter270.pth` | `8f90cebba7eefb9648054aa74e8c8664f23e643073ef033b99edfbe85c54f61c` |
