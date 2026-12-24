# ETPNav 单分支 C · 历史分叉恢复

**问题**　机器人走过一个分叉后，新观测能否帮助它识别先前放弃、现在值得返回的路线？本分支只干预高层 MOVE。原版 STOP 的概率、历史停止点逻辑、候选生成与底层控制不变。允许回退的代价全部进入原版路径长度和 SPL。

### 研究来源与边界

- [ETPNav](https://arxiv.org/abs/2304.03047) 自带全局 ghost 选择与经历史节点回退的能力。这里复用该动作空间。
- [BudVLN](https://arxiv.org/abs/2602.06356) 启发了回看历史决策的思路。它从历史状态重新构造监督轨迹，本分支只记录备选项，用当前专家动作监督重选。
- [MOON](https://arxiv.org/abs/2610.33546) 的触发消融提示错误干预会损害正常导航。本分支保留 KEEP，最多改选一次，不清空历史、不训练偏航分类器、不使用 GRPO。

这是独立设计。旧版的可见次数计数、停滞扣分和未参与训练的 MLP 已撤下。此版不使用 DUNE3D、SAFE、历史终局标签或额外指令进度网络。

### 决策和监督

1. 每条轨迹按图对象独立保存历史。每次确定执行动作后，记录当时从当前节点能看到、实际放弃的合法 ghost。键为 ghost ID 和历史锚点 ID。保存当时的跨模态向量、与执行动作的分差和步号。
2. 当前先运行冻结 ETPNav。原版选 STOP、预算耗尽、无合法历史备选时沿用原动作。只评估仍然存在、原版掩码允许、控制器实际锚点为历史节点且可达的备选。排除原首选。
3. 对每个备选共享投影 768→32。拼接当前候选、历史锚点、当时被放弃的候选和当前原首选的投影，再加两次分差、间隔步数、回退距离、首选相对 STOP 的分差和当前步号。通过 134→32→1 得到备选分数。总计 30,497 个可训练参数。
4. 将固定为 0 的 KEEP 与各备选分数一起做 softmax。仅当备选胜出且概率至少 0.5 时改选。末层零初始化，平局选 KEEP。原始 logits 和停止概率保持不变。这个概率用于动作选择，未经失败概率校准。
5. 训练时沿用原版 SPL 专家与冻结策略采样的混合轨迹，专家混入概率 0.5。专家选择某个历史备选时以该项为标签，其他合法 MOVE 标为 KEEP，即不由本分支接管。跳过专家 STOP、无效动作和无备选状态。专家只在训练时提供动作监督。用逐决策交叉熵更新分支，原版策略和 waypoint 冻结。

标签表示专家此刻是否倾向于历史备选。它无法证明过去某一步就是错误根源，也不能保证换边后最终成功。需统计实际触发数、成功救回、误干预带错和额外路程。门槛、每条最多干预一次和专家混入比例是首版设定。

### 运行

使用官方 ETPNav 环境和校验清单对应的源码、权重与数据，将 EDGEGEO_ETPNAV_ROOT 指向这份 ETPNav 源码根目录。目录需包含 train 与 val_unseen 两个数据划分。每次使用新 ID，输出在 outputs/failure_recovery 下。

```bash
python scripts/experiment.py check failure_recovery/failure_recovery --phase train --smoke
python scripts/experiment.py run failure_recovery/failure_recovery --phase train --smoke --id smoke01
python scripts/experiment.py run failure_recovery/baseline --smoke --id smoke01
python scripts/experiment.py run failure_recovery/failure_recovery --smoke --id smoke01 \
  --checkpoint outputs/failure_recovery/failure_recovery/smoke01/train/recovery.step1.pt
```

烟测为 1 次更新和每组 8 条验证指令。正式实验去掉三处 run 的 --smoke，换新 ID 和对应的 recovery.step500.pt。正式训练使用 R2R-CE v1.2 BERTidx train、seed 61、8 个环境、500 次更新、无梯度累积、AdamW、学习率 0.0003、20 步预热。每 50 次更新保存推理权重，不支持断点续训。正式验证使用固定 val_unseen 1,839 条、seed 100、8 环境、最多 15 次高层决策。烟测权重禁止用于正式验证。

训练看 updates.jsonl 的实际标签分布、梯度和 episode ID。评估看 decisions.jsonl 的逐步 KEEP 与候选概率、原选择和最终选择。两组的 result/stats_ep_ckpt_* 用于逐条比较。原版直接调用官方训练器的 eval，恢复组通过内存中的单个动作替换点接入，原项目文件保持不变。

## 六个独立的 ETPNav 适配版本

六版分别训练、各自保存和加载，均冻结 ETPNav 与 waypoint。保留上面的原 HFR 和官方 baseline。新版本只在至少执行一次移动后介入，最多一次，不能覆盖 STOP 或最后强制停止。控制器走完所选 ghost 对应的真实路径，下一次高层决策交还 ETPNav。这里借鉴论文机制，不声称复现原论文模型或结果。

| 版本 | 如何恢复 | 来源及改动边界 |
|---|---|---|
| belief | 对每个历史分叉和备选出口，跟踪其相对原首选的分差变化，用 0.7 旧值加 0.3 新值更新，再输入分差趋势和本步变化 | [BeliefNav](https://arxiv.org/abs/2611.38857) 的历史重评。这里没有语言阶段滤波或主动观测 |
| anchor | 用真实落脚点与上一目标的三维欧氏误差确认到达，保留最近一个仍有可执行备选、到达误差不超过 0.75 m 的历史分叉。起点视为已到达 | [LeaP-VLN](https://arxiv.org/abs/2611.20676) 的已确认锚点。只确认物理到达，未验证语义子任务完成 |
| repair | 在 KEEP、就地改选、回退换边之间分配概率，再在组内选边。两种恢复共享一个输出动作接口 | [FLARE](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhao_FLARE_A_Failure-Aware_Framework_for_Autonomous_Correction_and_Recovery_in_CVPR_2026_paper.pdf) 的轻重分级。使用导航动作，无机械臂重置技能 |
| localize | 按控制器实际经过的历史分叉分组，以从该处分出后的首次落脚误差、分差变化、图距离等信息给分叉和其出口分别打分 | [FaultEval](https://proceedings.mlr.press/v306/yan26r.html) 的时空定位。学习介入点，不输出根因类别 |
| counterplay | 训练时在原策略整条轨迹上选分差最小的历史备选，重新跑同一指令，只强制改选一次，以真实终局比较训练 | [CounterPlay](https://arxiv.org/abs/2609.21617) 的配对重试。每条试一项，未复刻多风格驾驶或多随机种子复验 |
| handoff | 同样做终局配对，额外允许当前节点直连的其他出口。用原策略接手后的终局学习一次干预是否有益 | [RecoveryChaining](https://www.merl.com/publications/TR2025-152) 的交还机制。采用一步交还，无自由长度的分层强化学习 |

### 监督和预算

前四版每批 8 环境，沿用混合专家采样。每个有标签的状态对 KEEP 加合法备选做交叉熵。repair 和 localize 用组内 log-softmax 加组分数，再与 KEEP 一起归一化，避免某组仅因出口多就更可能被选。最后按单个出口的联合概率做决策，阈值 0.5。分叉和当前节点是否直连按原控制器选中的 front 判定。

后两版只在 train 中调用重放环境。8 个环境先各执行一条原版贪心轨迹，再从对应起点重新执行。比较干预前各步节点、位置、朝向、原动作、合法备选的 ID、锚点与位置，坐标保留四位小数。有分歧或没有备选则排除该对。配对记录见 train/pairs.jsonl，其中 proposal.step 从 0 开始，评估 decisions.jsonl 的 step 从 1 开始。评分网络只接收在线观测，训练标签在两条轨迹都结束后产生。

- 原来失败、重试成功，或两次都成功且重试 SPL 高出 1e-5 以上，标记重试。其他情况标记 KEEP。两次都失败时没有哪个动作更好的证据，保守地标记 KEEP。
- 仅对实际试过的一条边与 KEEP 做二分类，未试过的边不做负样本。推理时选相对 KEEP 得分最高且严格为正、sigmoid 至少 0.5 的边。这些两两比较分数不组成一个概率分布。
- 每批 8 对对应 16 次闭环，500 次更新最少 8,000 次训练闭环。空批不更新，记录在 pairs.jsonl，累计超限退出。前四版 500 次更新共 4,000 次训练闭环。两类预算不能按相同仿真量比较。只支持从头训练，验证无重放、无专家、无梯度更新。

### 运行和审计

从仓库根目录执行。将 v 换成表中任一标识。两个 run 使用独立的 train 和 eval 目录。

```bash
v=repair
id=check01
python scripts/experiment.py run "failure_recovery/$v" --phase train --id "$id" --smoke
python scripts/experiment.py run "failure_recovery/$v" --id "$id" --smoke \
  --checkpoint "outputs/failure_recovery/$v/$id/train/recovery.step1.pt"
```

正式实验去掉 --smoke，使用新 ID 和本版本的 recovery.step500.pt。原版对照为同协议、同权重下的完整评估。BASELINE 指向该对照的原始统计目录。正式比较前须确认对照的版本、seed 和配置相同。脚本核验两组 1839 条 ID 和聚合值，按 613 条路线配对 bootstrap 一万次，单列有无干预的救回、带错、额外路程和 SPL 贡献。总路程差包含干预改变后续路线的影响。

```bash
python scripts/recovery_report.py --baseline "$BASELINE" \
  --eval "outputs/failure_recovery/$v/$id/eval" \
  --routes "$EDGEGEO_ETPNAV_ROOT/data/datasets/R2R_VLNCE_v1-2_preprocessed_BERTidx/val_unseen/val_unseen_bertidx.json.gz" \
  --out "outputs/failure_recovery/$v/$id/paired.json"
```

## 失败检测与选边解耦

hfr_split 仅重选历史出口。repair_split 允许就地纠正和历史回退，先按类内概率之和选类型，再选该类型的最高分出口。两版均复用父版本的合法候选、图连接和底层控制。首步、STOP、强制终止、无可用出口均不干预。每条最多改选一次。

1. 检测头读取冻结 ETPNav 中当前节点、原首选的语言条件表示，以及首选与 STOP 分差和当前步号。独立 sigmoid 大于 0.5 才接管。没有将各出口的概率乘到检测分数上。候选变化仍可能影响冻结主干的表示。
2. 在 train 上按原版贪心策略走到底。实际终点距目标超过 3 m 记为失败，同条指令各有效状态共用这个标签。每条轨迹内部先平均检测 BCE，再跨轨迹平均。标签表示原策略最终失败风险，不能指定最早选错的步骤，也不保证此时改选有益。
3. 选边头只在训练专家推荐合法备选且有多项可选时更新。损失为去掉 KEEP 后的条件交叉熵，Repair 的类型和出口共同接受该监督。仅一条出口时无需学习排序。两个头参数和梯度裁剪独立，检测和选边损失等权相加。每批记录原始终局标签、两项损失、可学习排序样本数和两个梯度范数。
4. 变更同时涉及解耦、终局监督及采样策略。旧版训练混入 50% 专家动作，新版只利用训练专家标注候选，绝不执行专家动作。验证无专家和终局输入。比较时不能把所有变化归因于解耦。
5. 每版独立 500 次更新，8 环境无累积，train seed 61，AdamW 3e-4，预热 20 次。评估只加载同版第 500 步，val_unseen 1839 条，seed 100。除官方对照外，各自与 HFR、Repair 原始结果配对。检测报告将触发时原版最终失败的占比和干预后实际救回分开。

队列使用 scripts/recovery_queue.py --after-recovery 等待原六组队列完成。每版先独立烟测 1 步和 8 条验证，再用新进程从头训练。若烟测、权重校验、轨迹核对失败，该版记录错误并跳过后续阶段。报告文件为 <版本>.paired.json 及 <版本>.vs_parent.json。

## Localize-Split 的反事实分叉监督

目标是定位“现在回到哪个分叉可能救回这条路线”。它不能标注最早犯错的时刻。检测、分叉、出口三个头参数独立，共 113477 个参数。复用 Localize 的历史出口集合、语言条件表示及落脚误差。首步、原 STOP 和强制结束不动。仅当原策略终局失败风险大于 0.5 时，先取预测成功增量最高的分叉，再取该分叉下最高分的出口。每条最多改一次 MOVE。为与其他解耦版保持一致，没有第二个收益阈值，即使所有分叉分数都为负也可能触发。

训练中每批 8 条 train 指令，分别原样贪心走完和从头重放两次。每次重放只覆盖一条历史边，之后交还冻结 ETPNav。先选有两个不同历史分叉的决策状态，再考虑同一分叉的两个出口，最后才是单出口。同等条件按较弱备选和原动作的分差选状态。该选择只用原策略分数，先确定探查方案再读取结局。每步核对历史节点、位置、朝向、原首选、候选 ID、接入节点及坐标。没有第二条合法边时仍执行第三次原策略闭环，缺失出口和不匹配前缀均不作定位或选边标签。

检测用原轨迹终点是否超过 3 m 的二元交叉熵，按指令平均。出口增量为换边后的成功指示减去原成功指示，救回为 +1，带错为 −1，同成败为 0。分叉目标取该分叉已试出口的平均增量。两个回归头分别按指令平均平方误差，三项损失等权、分开裁剪。单个出口的结果仅是这个分叉的一次估计。记录同状态双分叉对照次数及其中成败相反次数。没有把未试过的分叉当作失败。训练数据仅用 train，使用上游 eval 动作模式获取贪心轨迹。正式 val_unseen 每条仅闭环一次，不做分叉试走，回退代价计入 SPL。

按 500 更新、8 环境、无累积，计划 4000 个训练指令位、12000 次闭环，实际以 triplets.jsonl 与 updates.jsonl 为准。其余训练参数沿用解耦版。与原版 Localize 的交互预算不同，不能单独归因于解耦。队列 scripts/recovery_queue.py --after-split 等待前序两个解耦版本退出，再做独立烟测、正式训练、验证和审计。保留 localize_split.supervision.json、localize_split.paired.json（原版 ETPNav 对照）和 localize_split.vs_parent.json（原 Localize 对照）。

## MOON 持续偏航检测（moon_detector）

问题是冻结 ETPNav 原动作时，有多少失败能在 STOP 前被识别，以及多少成功会收到误报。参考 [MOON 第 3.1 节、附录 C.2–C.3](https://arxiv.org/abs/2610.33546)。只做检测，保留原始贪心策略、拓扑和执行器。没有清空历史或训练接管策略。使用 ETPNav 的语言条件当前节点、拟选节点、首选/次选和 STOP 概率，32 维 GRU 沿高层 MOVE 更新。未复现原文视觉语言大模型、动作文本和多数据集训练。

只在 train 拟合环境记录每次转向、移动和碰撞后的位姿，在闭环结束后取到密集参考路径的最小测地距离。只监督实际 MOVE 的出发时刻，当前超过 2 m 且之后第 3、6、9、12、15 个原子步中至少一半仍超过 2 m 为 LOST。可用未来点不足 3 个时仅判断当前。按批内实际出现的类别等权 BCE。没有均衡采样成败轨迹。每个更新 8 条原贪心闭环，无累积。500 步后在 train 内按场景、按路线哈希留出的约 7.5% 独立路线运行冻结版本，汇总成功指令的三步滑动平均 logit 最大值，使用有限样本修正分位数。固定使用第 500 步，无选择集。正式评估只使用随权重保存的主阈值，超过阈值才报警，STOP 及强制结束不报警。校准只与检测器拟合路线隔离，原 ETPNav 已在 train 上训练过，未见场景的误报率没有分布无关的上限保证。

执行 scripts/recovery_queue.py --after-localize。烟测单独 1 更新、8 条校准和 8 条验证，样本不足时阈值为正无穷（JSON null）。全量核对 1839 条所有原始导航指标与同机原版逐条相同。主指标为原版失败中至少一次报警比例和原版成功中至少一次报警比例，含立即 STOP。预定校准水平 10%，附报 1%、5%。终局失败不一定偏航，成功也可能曾经偏航。统计的是真实任务失败预警能力，无法推导换边后的救回数。
