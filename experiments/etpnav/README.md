# ETPNav 方法实验

共用的主基线是原版 ETPNav。单卡为 SR 56.88%、SPL 48.97%，双卡为 SR 57.04%、SPL 49.11%。各新方案用同一评估入口和并行设置跑关闭模块的对照。[评估协议与发布权重](../../docs/etpnav-baseline.md)

这个目录登记已接入 ETPNav 的方法。每个研究问题占一个目录，其中的 `study.yaml` 声明对照和变体，必要时提供独立运行入口。沿用 ETP-R1 上的想法时，保留原方案记录，并在这里新建 ETPNav 方案，记录对应的改动和独立训练配置。

当前可运行的是原版 [baseline](../baselines/official/study.yaml)。几何、指令进度与候选未来预测尚未接入 ETPNav。现有方案及状态见 [实验方案索引](../README.md)。
