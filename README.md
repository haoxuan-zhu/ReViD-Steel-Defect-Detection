# ReViD：可靠多视图板材表面缺陷检测

**项目作者、队长：朱昊轩（Haoxuan Zhu）**  
**参赛团队：Tensor Nexus**  
**赛题：2026 AIC「AI＋钢铁」板材表面缺陷检测**

ReViD 使用单个 RF-DETR ViT-B 检测器识别九类钢板表面缺陷。模型同时观察整图、局部切片和光度变换视图，把预测映射到原图后融合边界框，并根据多个视图是否支持同一位置的缺陷调整置信度。

## 比赛结果

| 半决赛方案 | 平台综合分 | 召回率 | 精确率 | mAP@0.5 |
|---|---:|---:|---:|---:|
| 047 最终单模型 | 72.70 | 87.81% | 30.53% | 69.53% |

最终方案处理了 920 张半决赛测试图像。在固定验证集上，保持权重、融合规则和输出阈值不变，只调整异物压入和结疤的视图取舍，误报从 3567 降至 3416，正确检出从 1724 变为 1723。[冻结配置](configs/inference.json) · [本地验证指标](references/validation_metrics.json)

## 方法与代码

| 环节 | 主要设计 | 实现 |
|---|---|---|
| 检测器训练 | 基础检测、光度一致性、实例查询对比、正样本去噪、整图到裁片的上下文迁移、低学习率稳定微调 | [训练阶段与交接轮次](TRAINING.md) |
| 实例特征 | 用类别正确且定位合格的教师特征建立分类队列，给学生查询增加类别监督 | [查询对比](src/contrastive/query_contrastive.py) |
| 位置与上下文 | 从已标注目标构造扰动查询；用目标可见比例及整图、裁片两次 IoU 检查筛选教师监督 | [正样本去噪](src/denoising/group_dn.py) · [上下文迁移](src/context/context_consistency.py) |
| 多视图推理 | 同一份权重处理不同尺度、光度和翻转，逐类选择视图，以 WBF 融合位置，再按跨方向及跨视图族支持度调整置信度 | [推理入口](predict.py) · [证据评分](src/flip_agreement.py) · [后处理](src/postprocess.py) |

## 先在 CPU 上运行后处理

在仓库根目录执行以下命令。示例用四个手工构造的候选框模拟对同一个缺陷的观测，输出融合后的类别、原图坐标和置信度。

```bash
python3 -m pip install numpy
python3 examples/postprocess_demo.py
```

## 环境

完整检测流程使用 Linux、NVIDIA CUDA 12.8、PyTorch 2.8.0 和 RF-DETR 1.11.0。正式环境中，前四个训练阶段使用 Python 3.11.13，后两个阶段与推理使用 Python 3.11.18。选择相应的解释器安装锁定依赖。下面以推理环境为例。

```bash
PYTHON_BIN=/path/to/python3.11.18 bash setup.sh .venv
.venv/bin/python check_environment.py --devices 0
```

## 图像推理

准备一份与九类检测头、模型架构和预处理兼容的 checkpoint，以及一组有权使用的 JPG 或 PNG。图片文件名和不含扩展名的文件名均应唯一。下面的命令将输入分配给一张 GPU，将输出写入一个新目录。

```bash
.venv/bin/python predict.py --input /path/to/images --weights /path/to/model.pth \
    --devices 0 --output runs/predict
.venv/bin/python verify_output.py --run runs/predict --no-reference
```

检测结果保存在 `runs/predict/submission.json`，每条记录包含文件名、类别、绝对像素坐标和分数。输出检查核对格式及输入覆盖情况。公开仓库提供模型配置和[七份权重的指纹及用途](references/models.json)；实际推理需要自行提供兼容权重。

## 训练与复现

[固定训练](train_fixed.py)按记录的轮次交接权重。[完整训练](train_complete.py)还会在验证集重新比较候选模型、视图及逐类阈值。原配方各阶段 GPU 数依次为 4、4、1、1、4、4。[训练说明](TRAINING.md) · [完整搜索流程](COMPLETE_WORKFLOW.md) · [跨硬件复现说明](REPRODUCTION.md)

**复现正式竞赛划分需要相应授权。** 取得原始竞赛工程与授权数据后，可按下表在本地配置输入。代码会检查文件身份、数据划分及训练轮次。图像、专家标注、逐图衍生清单、提交预测和权重由使用者在本地管理。

| 操作 | 本地资源 |
|---|---|
| 固定阶段训练 | 授权 JPG/XML 数据；原代码包的 `splits/training_inputs.json`、`splits/validation_inputs.json` 放到同名位置；预训练和阶段权重按 `references/models.json` 的相对路径放到 `weights/` |
| 完整验证与搜索 | 以上资源，以及原代码包的 `references/crop_manifest.json`、`references/crop_pixels.json`，放到同名位置 |
| 比较原始提交 | 原代码包的 `references/test_inputs.json`，以及本地的 `private/submission.zip` |
| 只运行 CPU 示例 | Python 和 NumPy |

源码完整性可用 Python 3.11 或更高版本运行 `python verify_files.py` 核对。训练、推理命令的详细参数分别见 `python train.py --help` 和 `python predict.py --help`。

## 许可证

项目原创代码采用 [Apache License 2.0](LICENSE)。第三方组件的作者和许可证见 [NOTICE.md](NOTICE.md)。
