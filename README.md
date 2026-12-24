# EdgeGeo-VLN

这里集中维护 VLN 基线评估、模块实验和微调代码。每个研究问题有自己的目录，研究方向可以独立增删。局部几何与全局任务匹配是其中一组实验。官方评估直接调用各自的原版模型，独立方法也可以使用自己的训练循环。

当前主基线为原版 **ETPNav**。官方发布权重双卡复现的 SR 为 **57.04%**，SPL 为 **49.11%**。[ETPNav 基准指标](docs/etpnav-baseline.md)

## 先看有哪些实验

在仓库根目录运行。列出和预览方案只需要 Python 与 PyYAML，不加载 Habitat、权重或 GPU。

```bash
python scripts/experiment.py list
python scripts/experiment.py plan baseline
python scripts/experiment.py plan official/etp_r1_sft
python scripts/experiment.py plan official/etp_r1_rft
python scripts/experiment.py plan geometry/G2 --phase train
python scripts/experiment.py plan local_global/both --phase eval
```

| 目录 | 研究问题 | 可用阶段 |
|---|---|---|
| [official](experiments/official/study.yaml) | ETPNav、ETP-R1 SFT 和 ETP-R1 RFT 原版各自表现如何？ | 单卡评估 |
| [geometry](experiments/geometry/study.yaml) | 单走廊中，学习距离和注意力融合各自有多少贡献？ | stock 对照、G1–G3 微调与评估 |
| [progress](experiments/progress/study.yaml) | 指令进度查询与全文查询有何差别？ | 两组独立微调与评估 |
| [local_global](experiments/local_global/study.yaml) | 局部、全局、两路联合和全图打分分别改变哪些动作？ | stock 对照、四组微调与评估 |
| [lg1](experiments/lg1/study.yaml) | 相对距离、置信度与障碍位置能否改善直连边排序？ | A、B、C、D、D2 |
| [ige](experiments/ige/study.yaml) | 哪种查询能从点云中提取对当前指令有用的证据？ | fixed、text、pose、shape、visual |
| [future](experiments/future/study.yaml) | P1–P5 的候选预测头能否在掩码下接收梯度？ | CPU 合成审计，尚无闭环训练入口 |

## 如何使用

- [ETP-R1 基准指标](docs/etp-r1-baselines.md) 记录官方 SFT、RFT 的单卡与双卡复现、逐条配对和权重校验。
- [实验工作流](docs/workspace.md) 包括新建研究方向、配置检查、独立微调、评估及配对复核。
- [依赖与数据](docs/setup.md) 说明外部模型目录、Habitat 和授权场景文件的准备方式。
- [原有训练和评估接口](docs/experiments.md) 保留 R2R-CE、RxR-CE、短训和断点恢复命令。
- [进度查询](docs/instruction-progress.md)、[局部与全局](docs/local_global_baseline.md)、[未来预测](docs/future_prediction.md) 记录各自假设和限制。

## 仓库结构

```text
experiments/           每个研究方向的 study.yaml 和可选独立入口
configs/
  backbone/            上游模型版本
  releases/            模型源码、权重和数据校验清单
  protocols/           训练预算和评估协议
  r2r/  rxr/           原有任务配置
edgegeo/
  components/          共享点云处理、几何编码、指令进度、融合等
  methods/             对候选特征或 MOVE 得分的干预
  adapters/            上游模型挂接与观测、图状态接口
  engine/              已有 ETP-R1 微调和评估循环
  experiments/         发现、预览、校验、执行和配对统计
  future/              独立候选预测头、监督目标与损失
scripts/               通用命令与历史实验入口
manifests/             固定样本清单
tests/                 CPU 回归测试
outputs/               按研究方向、组、运行 ID 和阶段隔离，Git 忽略
```

### 快速检查

```bash
python -m unittest discover -s tests -q
python scripts/experiment.py run future/P3 --phase audit --id cpu_demo
```

合成审计不训练导航策略，不产生 SR 或 SPL。真实实验需要对应模型环境与数据。依赖许可见 [LICENSE](LICENSE)。
