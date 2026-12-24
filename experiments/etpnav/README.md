# ETPNav 双分支方案

共用的主基线是原版 ETPNav。单卡为 SR 56.88%、SPL 48.97%，双卡为 SR 57.04%、SPL 49.11%。各新方案用同一评估入口和并行设置跑关闭模块的对照。[评估协议与发布权重](../../docs/etpnav-baseline.md)

第一路共用局部几何空间增强，第二路补充当前任务状态或后续决策信息。任务进度记忆、未来预测和失败恢复先作为第二路的三个独立方案，分别与共用的局部几何对照比较。

| 位置 | 分支 | 给高层规划提供的信息 |
|---|---|---|
| [local_geometry](local_geometry/README.md) | 共用局部几何 | 各候选边当前观测到的障碍、净空和可见范围 |
| [task_progress](task_progress/README.md) | 第二路 A | 已验证完成的动作、当前子指令和接下来应满足的条件 |
| [future_prediction](future_prediction/README.md) | 第二路 B | 到达各候选后可能出现的后续路径或空间 |
| [failure_recovery](failure_recovery/README.md) | 第二路 C | 重复失败或停滞时，是否应重选候选或回退到历史节点 |

比较顺序为原版 ETPNav、只加局部几何、局部几何分别加 A/B/C。各方案独立训练新增模块，使用相同的评估清单和并行配置。报告 SR、SPL、逐条救回与带错。失败恢复探查和回退产生的实际路程计入 SPL。

各目录中的说明是设计记录。当前已验证的运行入口为原版 [baseline](../baselines/official/study.yaml)。模块完成实际接入后，在对应目录增加 `study.yaml` 和运行入口。[实验方案索引](../README.md)
