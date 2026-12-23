# EdgeGeo 候选边预测分支审计

本地基线为 efc7144。每次只实例化一个 P 组，与当前单帧 IGE-Pose 并行。新增文件没有注册训练入口、加载实验权重、改写原有 rollout 或自动启动 Habitat。下文参数量均由 CPU 示例实例化计算。未进行数据集训练或导航评估。

## 从哪里读

1. [adapter.py](../edgegeo/future/adapter.py) 从 ETP-R1 当前图提取可选直连边，按原逻辑过滤 visited、非法候选和非当前 front。一个调用只处理一个环境的一次高层决策。
2. [model.py](../edgegeo/future/model.py) 定义预测头、读出和选边。检查 FutureBranch.forward 的输入和两个 detach。
3. [targets.py](../edgegeo/future/targets.py) 根据外部提供的未来记录构造离线标签。这里没有搜索最短路或访问真实目标的在线代码。
4. [loss.py](../edgegeo/future/loss.py) 依据 episode、rollout、决策步、ghost 四元组配对，拒绝重复、错步、错组和错词表，允许部分候选没有标签。
5. [audit_future.py](../scripts/audit_future.py) 和 [test_future.py](../tests/test_future.py) 可独立运行。

## 两路如何合并

- 局部路沿用 LocalGlobalReadout(POSE, 768)。从当前帧沿边取点，得到每边 51 维统计和 96×54 的点库，用原指令池化输出一个局部分数。13,195 个已有参数单独计算。
- 预测路读取原导航头当前返回的 gmap_embeds，复用其中已有的图和指令上下文。每条候选加上从当前 front 指向端点的相对右、前、上位移，单位为米。768 维向量经 LayerNorm 再与 3 维位移拼接，经 771→64、GELU 和单个任务头得到预测。全局信息的来源是现有图上下文，尚未证明它能表达剩余任务进度。
- 预测值解码后经一个无偏置、零初始化的线性层得到候选分数增量。仅在该层输入处截断预测梯度，防止导航损失把具有物理含义的输出直接改造成隐藏特征。预测损失训练 context 和 head，导航损失训练 score 和未冻结的局部路。ETP-R1 输入张量已 detach，DUNE3D 提取在 no_grad 内完成。预测损失单独训练时，score 始终为零。只训导航也无法训练预测器。
- 直连候选的分数为原始分数 + 局部分数 + 预测增量。复用 direct_group 与 hybrid_scores。原模型选 STOP 或非直连时保留原决策。原模型选直连时只在直连组内重新排序，训练分数保持该组总概率质量。推理必须读取 decision.choice，不可直接用 train_logits.argmax()。已有局部权重可产生非零分数，新分支初始只保证相对局部版的增量为零。
- 模块不会生成新候选或直接纠正错误 STOP。若 SR 瓶颈主要来自这两类错误，现有干预范围会限制收益。

## 各组独立定义

|组|每条候选的输出|离线监督和限制|新增参数|
|---|---|---|---:|
|P1|45 维 DUNE3D 均值|已执行候选落地后，用下一帧和接下来实际执行的走廊提特征。缺后继或有覆盖但无障碍点时跳过。Smooth L1|52,378|
|P2|6×5 栅格占据概率、1 个连通概率|默认格宽 0.5 m。未来深度按 Habitat 世界坐标投到候选端点坐标系。已知格和可判定连通性各用 BCE|51,454|
|P3|沿专家后缀每隔 1 m 取 3 个点，每点右、前、上 3 维|用已匹配的有序后缀按三维弧长插值。默认首点误差上限 0.25 m，截断尾部不计入 Smooth L1|50,002|
|P4|每类地标独立概率、房间类别分布|示例为 2 种地标和 2 种房间。可见地标用 BCE，房间用交叉熵。未提供的类别不计损失。真实词表有 L 个地标和 R 种房间时参数量为 49,408 + 66×(L+R)|49,672|
|P5|成功概率、成功时剩余行程、失败时恢复距离|一次实际分支闭环给出一个成功标签。距离为米，经 Softplus 后计算 Smooth L1。失败后未实际回退则不标恢复距离|49,606|

所有字段在本次决策内按有效标量取平均，各字段等权相加。counts 记录监督标量数，例如 P3 完整一条是 9，不能解读为 9 条路线。没有标签的决策返回可反传的零。后续训练时应单独统计每组标签覆盖和预测误差，并在聚合时排除缺标字段，不能把零损失解读为预测正确。

### P2 的未知区域

网格从候选端点向前延伸，第 0 行中间格是起点，最远行距端点 2.5 m。每格在 3 个高度检验深度可见性，全部可见可标空闲，人体高度范围内的障碍回波优先。相机正下方若无观测，仅允许由实际落脚位置落在半格半径内补充起点空闲证据。四邻域搜索执行两次。仅经过空闲格即可到远端则连通，把未知也放开仍不可达则阻断，其余情况不监督连通性。该近似基于平地，不保证机器人足迹可通过，也不能可靠判定楼梯或悬空。occupancy_target 也可直接接收外部对齐的三值网格。

### 需要审计的数据前提

- 每个 rollout 必须使用独立 ID。若在同一决策克隆并实测多个候选，标签保留原决策键。相同候选的重复实测应按独立重复编号组织，不能在一次 loss 里覆盖同一键。
- P1、P2、P4 需要采集器绑定真实执行边与未来观测，统一预测时域，禁止在线读未来。P1 是后续策略所选走廊的特征，随该策略改变。P2 的未来帧应限定相同窗口，禁止用整条最终轨迹补图。
- P3 需要另行确认专家进度和候选对应关系。matched=True 由数据侧提供，代码只检查首点和几何合法性。分叉、回环处不能仅凭最近点绑定。单一后缀给不出所有候选的反事实真值。
- P4 的地标和房间标注由外部提供，未包含 RGB 分类器。P5 需要同一策略、动作预算、成功定义和可复核的回退记录。未执行、日志中断不作负样本，达到规定步数上限的正式失败可标为已完成。观察到的成功率依赖后续策略。没有同状态多候选执行覆盖时，存在选边偏差。
- 当前没有接入数据清单、采集器、模型权重和正式训练循环。不能由合成测试推断 SR、SPL 或真实标签覆盖率。

## 最小调用

在原生 navigation 返回 out 且尚未重复加局部残差的位置调用。branch 和 local_head 在循环外只初始化一次，放在与原网络相同的设备。输入的 out 和 kwargs 保持原样。一个环境的调用示例如下。

```python
from edgegeo.future import Spec, FutureBranch, predict_current, prediction_loss
from edgegeo.future.targets import path_target

spec = Spec("P3")
branch = FutureBranch(spec, hidden=768).to(device)
decision = predict_current(branch, local_head, dune, out, kwargs, i,
                           graph, current, frame, episode, rollout, step)
# 在线动作只读取 decision.choice。以下仅示范离线配对。
label = path_target(spec, verified_key, start, endpoint, reference_suffix, matched=True)
report = prediction_loss(decision.prediction, [label])
```

脚本使用随机初始化、一个合成决策、两条直连边和一条非直连边。五组分别运行前向和反向，不调用优化器。测试中人为改动读出权重仅用于证明可改变直连选边并保留 STOP 概率。

```bash
python scripts/audit_future.py
OMP_NUM_THREADS=1 python -m unittest discover -s tests -q
```
