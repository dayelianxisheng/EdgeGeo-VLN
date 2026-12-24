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
