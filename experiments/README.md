# 实验方案索引

## 原版评估与 ETPNav 新方案

| 位置 | 用途 | 入口 |
|---|---|---|
| [baselines/official](baselines/official/study.yaml) | 固定公开权重的原版复现，提供同底座对照 | `baseline`、`official/etpnav`、`official/etp_r1_sft`、`official/etp_r1_rft` |
| [etpnav](etpnav/README.md) | 任务进度记忆、未来预测、失败恢复分别对照原版，独立获益后再结合局部几何 | `failure_recovery/baseline`、`failure_recovery/failure_recovery` |

## ETP-R1 历史方案

下列方案各有自己的配置，同时复用 ETP-R1 训练与评估入口。表中的对照指各方案内部的比较对象。

| 方案 | 研究问题 | 对照 | 变体 |
|---|---|---|---|
| [geometry](etp_r1/geometry/study.yaml) | DUNE3D 编码和注意力融合各自有多少贡献？ | `stock` 为原版对照，G1 为 G2/G3 的消融参照 | G1 学习几何与注意力、G2 解析几何与注意力、G3 学习几何与线性残差 |
| [lg1](etp_r1/lg1/study.yaml) | 哪些候选边几何量影响直连 MOVE 的排序？ | `A` 绝对特征 | 相对几何、观测置信度、障碍位置与可见段 |
| [ige](etp_r1/ige/study.yaml) | 用哪些提示查询走廊里的点？ | `fixed` 固定查询 | 文本、位置、走廊形状、候选图像 |
| [progress](etp_r1/progress/study.yaml) | 估计的当前子句能否更好地查询同一组几何？ | `full` 全文查询 | `clause` 进度查询 |
| [local_global](etp_r1/local_global/study.yaml) | 局部几何分数和全局任务分数各自能救回多少指令？ | `stock` 原版 | 局部、全局、两路联合、全局扩大到所有合法 MOVE |

## 独立原型

[future](prototypes/future/study.yaml) 的 P1–P5 各自预测未来几何、占据连通性、专家后继路径、地标与房间、或执行结果。当前阶段为 CPU 合成审计，尚无导航训练或闭环评估入口。

```bash
python scripts/experiment.py list
python scripts/experiment.py list --group etp_r1
python scripts/experiment.py list --group prototypes
python scripts/experiment.py plan geometry/G2 --phase train
```
