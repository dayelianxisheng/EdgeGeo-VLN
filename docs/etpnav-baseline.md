# ETPNav 主基线

新一轮 EdgeGeo-VLN 采用原版 ETPNav 的官方发布权重 `ckpt.iter12000.pth`。下表记录 2026-12-24 的 R2R-CE Val-Unseen 纯评估结果。

| 评估 | 成功指令 | SR ↑（%） | SPL ↑（%） | OSR ↑（%） | NE ↓（m） | TL（m） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 作者论文表 3 | — | 57.21 | 49.15 | 64.71 | 4.71 | 11.99 |
| 本地双卡，102 + 103 | 1049 / 1839 | 57.04 | 49.11 | 63.89 | 4.74 | 11.50 |
| 本地单卡，103 | 1046 / 1839 | 56.88 | 48.97 | 63.73 | 4.75 | 11.52 |

双卡复现的 SR 和 SPL 分别比论文低 0.17 和 0.04 个百分点。新模块的增益以相同评估协议下的本地结果计算。单卡开发使用单卡对照，双卡实验使用相同的进程数和分片复核。论文值用于标注复现差距。[ETPNav 论文表 3](https://arxiv.org/pdf/2304.03047#page=8)

## 评估配置与来源

- 上游源码为 `160e65fe5d23ad83d024d57d710e47be6892fc68`，入口为原版 `run.py` 和 `run_r2r/iter_train.yaml`。官方权重 SHA-256 为 `4e70d2a1b4a6cfb32158901b7300cbc2be657641f16c9a17f35ca8570470d8b3`。[官方权重](https://modelscope.cn/models/admagic/ETPNav/files) · [权重及数据校验清单](../configs/releases/etpnav_r2r.sha256)
- R2R-CE v1.2 BERTidx 的 `val_unseen` 包含 11 个场景和 613 条独立参考路线，每组评估 1,839 条指令各一次。两组均使用 RTX 6000 Ada、每卡 8 个环境、种子 100、原版候选生成与 STOP、连续控制、允许滑动、15 次高层决策上限和 3 m 成功阈值。全模型冻结，训练样本数和优化更新步数均为 0。
- 双卡实验 `etpnav_full_2n_1523` 由 103 和 102 各运行一个进程，分别评估 920 和 919 条指令。单卡实验 `etpnav_1gpu_20261224_1600` 在 103 完成。正式分母均为 1,839 条，烟测另计。

## 运行主基线

将 `EDGEGEO_ETPNAV_ROOT` 指向含官方源码、数据和权重的 ETPNav 根目录，并在对应 Habitat 环境执行以下命令。双卡数值来自上文记录的双机实验，这个入口使用单卡协议。

```bash
python scripts/experiment.py plan baseline
python scripts/experiment.py check baseline
python scripts/experiment.py run baseline --id etpnav01
```

`baseline` 与 `official/etpnav` 使用同一个配置和输出目录。新几何模块接入后，应以相同入口关闭模块进行配对，保持候选生成、控制、STOP 和评估样本一致。现有适配器训练入口和已有模块权重对应 ETP-R1，ETPNav 模块微调需要独立接入和验证。
