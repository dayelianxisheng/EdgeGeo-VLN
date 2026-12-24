# 实验工作流

## 1. 选择底座和对照

同一研究问题使用相同的模型权重、样本、种子和并发配置。官方评估与实验适配器分开运行。适配器通过自己的数据注册逻辑排序指令，配对时优先使用同一入口的 stock。

新一轮采用 [ETPNav 主基线](etpnav-baseline.md)。`baseline` 在 [主基线配置](../configs/baseline.yaml) 中指向 `official/etpnav`，可运行官方单卡评估。现有几何、指令进度和局部全局训练入口仍调用 ETP-R1。迁移到 ETPNav 后，先在新入口用关闭模块的原版策略复核基线，再进行同协议的微调对照。

| 实验名 | 权重 | 数据版本 | 接入方式 |
|---|---|---|---|
| baseline（official/etpnav） | ckpt.iter12000.pth | R2R-CE v1.2 BERTidx | ETPNav 原版 |
| official/etp_r1_sft | ckpt.iter25000.pth | R2R-CE v1.3 XLM-R | ETP-R1 在线 DAgger SFT |
| official/etp_r1_rft | ckpt.iter270.pth | R2R-CE v1.3 XLM-R | ETP-R1 强化微调 |
| geometry/stock、local_global/stock | ckpt.iter270.pth | R2R-CE v1.3 XLM-R | 适配器入口，关闭全部干预 |

上游仓库与版本见 [ETPNav](../configs/backbone/etpnav.yaml) 和 [ETP-R1](../configs/backbone/etp_r1.yaml)。权重分别来自 [ETPNav 发布目录](https://modelscope.cn/models/admagic/ETPNav/files) 和 [ETP-R1 发布包](https://huggingface.co/datasets/cepillarskeira/ETP-R1-extra-files/tree/main)。新入口按清单检查文件内容。同名权重可能来自本地重新训练。ETP-R1 纯评估日志中的 iteration 是恢复训练计数，判断加载哪个模型要看路径、SHA-256 和网络层报告。

在相应的模型环境中运行下列命令，路径指向包含 run.py、data 和 pretrained 的上游目录。使用固定版本的干净源码。旧环境的可选 TensorFlow 补丁会改变文件哈希，不能当作未经修改的官方对照。

```bash
export EDGEGEO_ETPNAV_ROOT=/path/to/ETPNav
export EDGEGEO_ETP_R1_ROOT=/path/to/ETP-R1
python scripts/experiment.py check baseline
python scripts/experiment.py run baseline --id etpnav01
python scripts/experiment.py check official/etp_r1_sft
python scripts/experiment.py check official/etp_r1_rft
python scripts/experiment.py run official/etp_r1_rft --id rft01
```

`plan` 只预览参数。`check` 用原版配置解析器检查设置及已提供的文件，缺少的适配器输入会列在 required_before_run，不做仿真。`run` 才实际执行，并要求真实文件和新的运行 ID。check 不替代场景渲染、GPU 烟测或梯度验证。

## 2. 独立训练与评估

[r2r_single](../configs/protocols/r2r_single.yaml) 为当前 ETP-R1 适配器定义 200 次更新、8 个并行环境、每次更新 8 个 rollout、不做梯度累积、预热 20 次。计划 1600 次 rollout，实际唯一样本数从训练状态读取。全量评估用 seed 100、8 环境、1839 条指令、613 条参考路线。两版数据的初始朝向存在差异。历史实验可能用了不同环境数或种子，需按当时记录解释。

下面的 G2 使用解析距离，无需 DUNE3D 初始化。其余使用 DUNE3D 的训练变体需额外传入 `--dune-checkpoint /path/to/best_dune3d.pt`。G1、G2、G3 及其他新方法各自微调。每条命令只执行选中的组和阶段。

```bash
python scripts/experiment.py plan geometry/G2 --phase train
python scripts/experiment.py check geometry/G2 --phase train
python scripts/experiment.py run geometry/G2 --phase train --id trial01
python scripts/experiment.py run geometry/G2 --phase eval --id trial01 \
  --checkpoint outputs/geometry/G2/trial01/train/result/adapter.step200.pt
python scripts/experiment.py run geometry/stock --phase eval --id trial01
```

适配器可以用 `--manifest` 指定相同划分的子集。子集单独报告分母。新入口检查适配器记录的底座哈希、采样、读出方式、指令查询及分段方式。旧权重没有底座哈希时可通过[旧接口](experiments.md)回放，单独标明来源。当前通用入口固定的是 R2R-CE，RxR-CE 仍使用原来的任务命令。

## 3. 增加新方向

先在 [方案索引](../experiments/README.md) 确定底座和研究问题。不同研究问题各建一个目录，同一方法的单因素消融放在同一个 `study.yaml` 的 `variants` 下。每个方案记录自己的问题、协议、对照和干预位置。公共点云处理、编码器和融合组件放在 `edgegeo/components/`。

若研究全新架构，可参考 [future 入口](../experiments/prototypes/future/run.py)。ETPNav 方法放在 `experiments/etpnav/<方案>/`，独立原型放在 `experiments/prototypes/<方案>/`。目录末级名称是全仓唯一的方案 ID，分组路径不会改变已有 CLI 名称或输出目录。下面以独立审计为例。

```yaml
title: Temporal relation audit
question: Does temporal context change the decision?
protocol: synthetic
backend: custom
control: current
variants:
  current: {label: Current frame only, frames: 1}
  history: {frames: 3}
```

自定义 run.py 接受 `--plan <绝对路径>`。从该 JSON 读取 variant、settings、phase、output 与 upstream。入口自行核对特有输入、权重、数据范围并保存报告。新协议放入 configs/protocols，声明实际支持的 train、eval 或 audit 阶段。只开放已实现的阶段。custom 默认只校验入口文件，退出 0 表示程序执行完成，指标有效性由该方向的验证逻辑负责。

`list` 按分组和方案显示阶段、变体名称及对照。用 `list --group etp_r1` 单独查看 ETP-R1，用 `list --flat` 查看原来的逐行格式。运行结果记录方案目录和变体名称，旧命令仍可用。

## 4. 结果归档与比较

每次运行写入 `outputs/<方向>/<组>/<运行ID>/<阶段>/`，同路径拒绝覆盖。plan.json 记录执行计划、代码提交和工作树状态，inputs.json 记录所校验的输入，run.log 保留程序输出，status.json 记录开始、结束、状态和退出码。原生评估的逐条 JSON 位于 result 下，report.json 是核验后的汇总。适配器训练的实际更新、唯一样本和权重在 result 下。服务器部署另记同步的代码提交和远端目录。归档、数据、模型权重均不入 Git。

配对脚本要求两份完整的同协议逐条文件、当前组的聚合 JSON 和路线映射。映射格式为 `{"指令ID": ["路线ID", "场景ID"]}`。相同 ID 无法证明起始位姿相同，请先核对协议。评估差值为当前组减参考组，同一条路线的三条指令一起做 10000 次配对重采样。

```bash
python scripts/baselines/compare.py --current current.json --reference control.json \
  --routes routes.json --aggregate current_mean.json --output paired.json
```
