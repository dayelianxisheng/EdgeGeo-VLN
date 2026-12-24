# EdgeGeo-VLN

这里集中维护 VLN 基线评估、模块实验和微调代码。每个研究问题有自己的目录，研究方向可以独立增删。局部几何与全局任务匹配是其中一组实验。官方评估直接调用各自的原版模型，独立方法也可以使用自己的训练循环。

当前主基线为原版 **ETPNav**。官方发布权重双卡复现的 SR 为 **57.04%**，SPL 为 **49.11%**。[ETPNav 基准指标](docs/etpnav-baseline.md)

## 先看有哪些实验

在仓库根目录运行。列出和预览方案只需要 Python 与 PyYAML，不加载 Habitat、权重或 GPU。

```bash
python scripts/experiment.py list
python scripts/experiment.py list --group etp_r1
python scripts/experiment.py plan baseline
python scripts/experiment.py plan official/etp_r1_sft
python scripts/experiment.py plan official/etp_r1_rft
python scripts/experiment.py plan geometry/G2 --phase train
python scripts/experiment.py plan local_global/both --phase eval
```

| 目录 | 内容 | 当前可运行范围 |
|---|---|---|
| [baselines](experiments/baselines/official/study.yaml) | ETPNav 主基线、ETP-R1 SFT/RFT 原版对照 | 官方单卡评估 |
| [etpnav](experiments/etpnav/README.md) | 新一轮 ETPNav 方法方案 | 已有原版基线，方法入口待接入 |
| [etp_r1](experiments/README.md#etp-r1-历史方案) | 几何消融、几何特征、指令进度、点云查询、局部与全局打分 | ETP-R1 微调与评估 |
| [prototypes](experiments/prototypes/future/study.yaml) | P1–P5 候选未来预测 | CPU 合成审计 |

每个方案有独立的配置目录，方案内的变体用 `方案/变体` 选择，例如 `geometry/G2`。完整的 [方案索引](experiments/README.md) 列出各方案的对照与变量。

## 如何使用

- [ETP-R1 基准指标](docs/etp-r1-baselines.md) 记录官方 SFT、RFT 的单卡与双卡复现、逐条配对和权重校验。
- [实验工作流](docs/workspace.md) 包括新建研究方向、配置检查、独立微调、评估及配对复核。
- [依赖与数据](docs/setup.md) 说明外部模型目录、Habitat 和授权场景文件的准备方式。
- [原有训练和评估接口](docs/experiments.md) 保留 R2R-CE、RxR-CE、短训和断点恢复命令。
- [进度查询](docs/instruction-progress.md)、[局部与全局](docs/local_global_baseline.md)、[未来预测](docs/future_prediction.md) 记录各自假设和限制。

## 仓库结构

```text
experiments/           按原版基线、ETPNav、ETP-R1 和独立原型分组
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
