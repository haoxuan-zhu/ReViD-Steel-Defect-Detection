# 固定训练流程

**建议原四卡RTX 5090配置及固定软件环境配合本流程，省去大量重复选模与参数搜索，为评委老师节省复现时间，并减少额外计算差异对冻结方案的影响。**

本流程复现最高成绩模型的既定训练路径：固定各阶段交接轮次，保留原训练器、逐轮验证和学习率调度，最后使用冻结推理配置。已完成的候选、阈值及视图选择直接沿用，省去多候选预测与重复搜索，并减少重新选择造成的路径变化。完整开发能力另由[完整训练流程](COMPLETE_WORKFLOW.md)提供；两套入口共用核心实现。

本页命令在算法代码目录执行；从其他目录调用时使用脚本完整路径。外部数据、环境与输出采用使用者指定的路径。固定入口已包含中间各阶段的原生基础验证；额外的1920完整验证可按需选做，最后核对最终模型即可。

GPU与软件建议及其原因见[硬件与数值一致性](REPRODUCTION.md#硬件与数值一致性)。只能更换显卡时，可按[完整训练流程](COMPLETE_WORKFLOW.md)重新选模、选参并验证。

## 训练谱系

公开完整RF-DETR ViT-B初始化 → 基础训练 → 光度一致性 → 查询特征对比 → 正样本去噪（复赛最终模型） → 上下文迁移 → 低学习率稳定微调（半决赛最终模型）。

前四阶段直接保留复赛形成基模的实际训练路径。网络具有九类输出，原逐轮验证及学习率反馈采用当时复赛八类范围；后两阶段采用九类验证。固定复现不把历史阶段的反馈口径改成新口径，以保持学习率调度一致。最终半决赛预测和完整评价均为九类。

| 阶段参数 | 含义 | 训练周期上限 | 固定交接轮次 | GPU数 | 每卡批量 | 梯度累积 | 主学习率 |
|---|---|---:|---:|---:|---:|---:|---:|
| base | 基础训练 | 100，Plateau | 44 | 4 | 2 | 6 | 1e-4 |
| robust | 光度一致性 | 8，余弦 | 7 | 4 | 2 | 6 | 1e-5 |
| contrastive | 查询特征对比 | 2，余弦 | 1 | 1 | 2 | 24 | 1e-5 |
| denoising | 正样本去噪 | 4，余弦 | 3 | 1 | 2 | 24 | 1e-5 |
| context | 上下文迁移 | 4，余弦 | 1 | 4 | 2 | 6 | 1e-5 |
| stabilize | 稳定微调 | 4，余弦 | 1 | 4 | 2 | 6 | 2.5e-6 |

轮次从1开始。各阶段有效批量均为48，末尾不足完整累积窗口的批次按原实现处理。余弦周期保持8/2/4/4/4，不缩短为固定交接轮数。基础训练的调度依据原逐轮验证分数；原开发训练完成46轮，选中第44轮。固定复现仍由本轮验证结果触发Plateau降学习率，实际降学习率时点记录在训练日志中。逐轮验证沿用训练器内部的置信度评价规则，与训练后的完整推理参数搜索分开。

## 从公开初始化执行固定训练流程

前提是已按README准备两个新环境、授权数据和四张可见RTX 5090。六阶段设备数依次为4/4/1/1/4/4，每卡批量及梯度累积按上表执行，有效批量均为48。保持配置中的BF16与原实现的数值设置；记录GPU型号、驱动及实际软件版本。原权重的跨硬件推理和固定重训实测见 `REPRODUCTION.md`。训练输出与临时文件均放数据盘，临时目录使用短路径，避免多进程套接字的路径长度限制。建议至少为运行输出保留80GiB可用空间，原始数据和环境另计；以实际空间检查为准。

```bash
mkdir -p /data/tmp /data/results
/data/envs/steel-semifinal/bin/python train_fixed.py   --data /data/authorized/train   --output /data/results/fixed_training   --tmp-dir /data/tmp   --prefix-python /data/envs/steel-prefix/bin/python   --later-python /data/envs/steel-semifinal/bin/python
```

`train_fixed.py` 从公开初始化开始，后续阶段显式读取上一阶段新训练的输出。随包阶段权重只用于单阶段检查，不能替代上述完整训练中的阶段输出。每个阶段记录数据校验、运行配置、初始化SHA、训练历史及 `training/fixed_reproduction/selection.json`。总入口最终生成 `completion.json`。

## 单阶段检查与恢复

下例检查上下文阶段，默认初始化为随包复赛最终模型；`--initial-weights` 可明确指定本次重训产生的前一阶段权重。

```bash
/data/envs/steel-semifinal/bin/python train.py --mode fixed --stage context \
  --data /data/authorized/train --output /data/results/context_check \
  --tmp-dir /data/tmp --devices 0,1,2,3 --admission
```

`--admission` 执行短反向、验证及检查点检查；`--prepare-only` 核对数据与配置。这两项用于启动前检查，与正式训练分开保存。

正式阶段中断后，用同一 `train.py` 命令、相同模式和初始化参数，添加 `--resume` 指向对应完整 `.ckpt`。基础阶段默认保存在 `<阶段输出>/training/`，其余阶段默认在 `<阶段输出>/checkpoints/`；具体以实际文件为准。`.pth` 用于阶段间初始化，完整 `.ckpt` 用于同阶段恢复。

固定训练的恢复示例采用尚未到达交接轮次的多轮阶段，见[训练中断如何接续](TROUBLESHOOTING.md#训练中断如何接续)。两个总入口均用于新任务；中断后的单阶段恢复需继续保留原 `--initial-weights`、模式、设备和输出目录。已正常完成固定交接的阶段直接向后衔接。

## 训练后验证与预测

从 `completion.json` 读取 `final_weight`，执行与随包模型相同的冻结推理配置：

```bash
/data/envs/steel-semifinal/bin/python validate.py --data /data/authorized/train   --output /data/results/retrained_validation --devices 0,1,2,3   --weights /data/results/fixed_training/stabilize/training/fixed_reproduction/model.pth
/data/envs/steel-semifinal/bin/python predict.py --input /data/authorized/semifinal_test   --output /data/results/retrained_prediction --devices 0,1,2,3   --weights /data/results/fixed_training/stabilize/training/fixed_reproduction/model.pth
```

固定训练流程不重新拟合阈值或后处理。重新训练允许受底层数值实现影响出现差异，需使用相同验证来源与评价器比较，而不是要求权重文件SHA相同。文件SHA用于随包资产身份及传输核验。
