# 运行注意与常见问题

本页命令在本文件所在的算法代码目录执行。在其他目录调用时，将脚本名及显式传入的相对权重、依赖清单等路径改为对应的完整路径；数据、输出、环境和临时目录使用明确的绝对路径，含空格或中文的路径加引号。随包代码、配置和模型按脚本所在位置定位，解压后保持各材料目录之间的相对位置。

验证安排见[固定训练流程](TRAINING.md#训练后验证与预测)和[完整训练流程](COMPLETE_WORKFLOW.md#运行安排)：固定流程的中间外部1920复核可选，原生回调保留；完整流程保留用于选模、选参的完整验证。

## 环境、资源与输入

| 现象 | 检查与处理 |
|---|---|
| 缺少依赖、版本检查失败 | 使用README指定的阶段解释器；前四阶段对应 `requirements-prefix.txt`，后两阶段及最终推理对应 `requirements.txt`。前期解释器执行 `check_environment.py --requirements requirements-prefix.txt`，后期执行 `check_environment.py`；分别执行 `-m pip check`，按清单核对安装。 |
| 安装中断后提示环境目录已存在 | `setup.sh` 每次创建新环境。检查安装日志中的网络或依赖错误，处理后改用尚不存在的环境路径重新执行同一安装命令。 |
| GPU不可见或编号不符 | 先运行 `check_environment.py`；`--devices` 使用当前进程可见GPU的逻辑编号。训练保持阶段表中的卡数，预测可按可见设备分片。 |
| 显存不足 | 检查同卡其他作业、可用显存，以及分辨率和精度是否与配置一致。多卡预测按图片分配任务，增加卡数可提高总吞吐，但不会降低单张图片的显存需求。 |
| 多进程提示临时路径过长 | 用 `--tmp-dir` 指定与输出目录处于同一文件系统、已存在且可写的短目录，例如 `/data/tmp`。代码要求该路径不超过40个UTF-8字节；中文字符按编码字节计数。 |
| 新任务提示输出目录已存在 | 为新训练、验证或预测指定尚不存在的输出目录；中断训练按下一节从原目录恢复。 |
| 数据或文件校验失败 | 先运行 `verify_files.py`，再运行 `validate.py --data 原始训练目录 --check-data-only`。检查解压层级、数据版本和同名JPG/XML配对；固定划分及裁片通过本地授权清单重建。 |
| 检查点保存空间不足 | 完整训练断点还包含优化器等状态，保存时需要临时空间。固定训练运行输出建议预留至少80GiB，原始数据、环境另计；完整流程还需容纳多个候选的原始预测与搜索产物。检查实际可用空间后再启动。 |
| 完整流程GPU暂时空闲 | 候选前向完成后会进入CPU融合及参数搜索。结合CPU进程、阶段日志和搜索目录的 `progress.json` 查看曲线生成进展；`--workers` 控制曲线生成并发。曲线生成后仍有选择与重放，以搜索的 `completion.json` 确认该步完成。 |
| 部分图片没有预测条目 | JSON仅记录检测框。检查 `run.json` 的 `processed` 和 `inputs`，确认这些图片已处理；无检出与未处理分别判断。 |

同型号显卡也建议尽量对齐原阶段驱动和软件构建。有限精度运算、底层内核及并行归约的差异可能经梯度与EMA更新传递到重训权重和预测。环境记录及计算原因见[硬件与数值一致性](REPRODUCTION.md#硬件与数值一致性)。

## 训练中断如何接续

`train.py --resume` 恢复同一阶段的完整 `.ckpt`；阶段导出的 `model.pth` 用于下一阶段初始化。恢复时保持原阶段的解释器、`--mode`、输出目录、设备和初始化参数；原命令指定过 `--initial-weights` 或 `--checkpoint-dir` 时一并保持。

基础阶段默认检查点为 `<阶段输出>/training/last.ckpt`；其余阶段默认为 `<阶段输出>/checkpoints/last.ckpt`。以实际生成文件为准。`--checkpoint-dir` 仅用于查询对比、正样本去噪两个阶段。

以下示例适用于固定训练链的光度一致性阶段：已保存完整断点、尚未达到第7轮固定交接点，并继续使用本轮基础阶段的新权重作为相同初值：

```bash
/data/envs/steel-prefix/bin/python train.py --mode fixed --stage robust \
  --data /data/authorized/train --output /data/results/fixed_training/robust \
  --tmp-dir /data/tmp --devices 0,1,2,3 \
  --initial-weights /data/results/fixed_training/base/training/fixed_reproduction/model.pth \
  --resume /data/results/fixed_training/robust/checkpoints/last.ckpt
```

`train_fixed.py` 和 `train_complete.py` 是新任务总入口，没有总流程 `--resume` 参数。总流程中断后，用 `train.py` 接续未完成的阶段，再按阶段顺序执行后续操作；已达到固定交接轮次的阶段，直接使用 `training/fixed_reproduction/selection.json` 中的模型路径继续交接。恢复遇到已有轮次结果与检查点进度不一致时，先核对日志和检查点对应关系，保留原目录。完整流程按[完整训练说明](COMPLETE_WORKFLOW.md)保留候选验证和搜索，使用所选权重及其配套推理配置。

CPU搜索失败而 `validate.py --save-raw` 已完整结束时，可保留验证输出，按完整训练说明为 `search.py` 指定新的输出目录重做CPU步骤，无需重复模型前向。

## 结果如何核对

原模型或新训练模型处理同一官方920张图后，均可执行 `verify_output.py --run 输出目录`，检查格式、覆盖和与原提交的差异。处理少量样例、新图片或本地验证输入时，增加 `--no-reference`；本地验证的 `--run` 应指向 `<验证输出>/predict`。该命令核对输出格式与覆盖；模型效果由同一有标签验证集上的P、R、AP及综合分评价。

查看预测错误先读 `worker.*.log`；训练错误先读总入口的 `<阶段>.log` 及对应阶段日志。保留实际命令、首个异常和已完成产物，便于定位环境、输入或具体阶段的问题。
