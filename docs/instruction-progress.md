# 指令进度引导的候选边几何查询

此分支沿用 ETP-R1 的候选边和单帧 DUNE3D 走廊采样。进度模块读取完整指令、沿途的全景特征、已执行运动产生的位移与转向。它估计当前子句及下一子句，再把相应词元的先验加到 DUNE3D 的语言注意力分数。得到的语言查询读取该候选的近、中、远段特征，输出与候选特征等维的残差。原规划器同时接收加过残差的候选特征和完整指令。

| 组件 | 实现 |
| --- | --- |
| 子句划分 | 在 R2R-CE 的英文 XLM-R 词元上按标点和动作连接词切分 |
| 进度估计 | GRU 编码每一步的全景特征与相对运动。概率从首句开始，每次真实状态变化可保留在原子句或向下一句推进 |
| 跨模态查询 | 当前与下一子句的权重为 1 和 0.5，再加少量全句词元权重。只有一个子句时使用原语言查询 |
| 优化 | 冻结 ETP-R1，用原高层 DAgger 损失更新 DUNE3D、残差融合和进度分支 |

进度由高层选边损失间接监督。输出概率是否对应人工判断的指令阶段需要独立验证。规则切分和推进模型是首版假设，目前支持英文 R2R-CE。进度特征只依赖当前及过去的已执行轨迹。

使用同一份训练清单对照 `--geometry-query full` 与 `--geometry-query progress`，各自训练并用各自的适配器评估。R2R 默认配置为 800 次更新、8 个环境。评估使用同一 `val_unseen` 清单。

```bash
PYTHONPATH=. python scripts/train.py --etp-root "$ETP_R1_ROOT" --config configs/r2r/train.yaml \
  --geometry-query progress --dune-checkpoint "$DUNE_PRETRAIN" --output outputs/progress_train

PYTHONPATH=. python scripts/evaluate.py --etp-root "$ETP_R1_ROOT" --config configs/r2r/eval.yaml \
  --geometry-query progress --checkpoint outputs/progress_train/adapter.step800.pt \
  --trace-geometry --output outputs/progress_eval
```

`--trace-geometry` 写出每个决策中有局部候选时的子句概率、候选 ID 及近中远段注意力。也记录在同一组候选、相同权重下使用全文查询时的段注意力，供归因检查。
