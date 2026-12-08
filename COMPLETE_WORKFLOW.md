# 完整训练流程与重新选模

复现既定方案建议优先使用[固定训练流程](TRAINING.md)，沿用已选交接轮次和推理配置，节省重复搜索时间。

**完整训练流程用于根据实际训练结果重新确定模型与推理参数。** 它保留数据准备、各阶段候选训练、完整验证、九类参数搜索及阶段交接，并与固定训练流程共用核心算法实现。提供该入口是为了保留完整开发能力；多候选反复进行多视图预测与参数搜索，因此比固定训练流程耗时更长。

只能更换显卡时，原轮次、视图、融合参数和阈值与新输出的匹配程度可能改变；完整训练流程通过本地验证重新选择这些内容，使模型与参数适配本次重训结果。GPU及阶段卡数建议、计算差异原因见[复现说明](REPRODUCTION.md#硬件与数值一致性)。

以下命令在算法代码目录执行，供完整开发流程使用。环境与输入路径由使用者指定；换目录执行时使用脚本完整路径。完整入口与固定入口共用核心代码。

```bash
mkdir -p /data/tmp /data/results
/data/envs/steel-semifinal/bin/python train_complete.py   --data /data/authorized/train --output /data/results/complete_workflow   --tmp-dir /data/tmp   --prefix-python /data/envs/steel-prefix/bin/python   --later-python /data/envs/steel-semifinal/bin/python   --eval-devices 0,1,2,3 --workers 32
```

每阶段使用原训练器完成其周期和停止规则，提取原生验证总分最佳与AP最佳两类候选，按权重SHA去重。各候选重新生成640原图及1280裁片的全部视图预测，再执行同一九类完整搜索；只有完整本地分严格超过已保留模型时才替换交接模型，否则后续阶段继续从已保留模型出发。测试集和平台分不作为该入口的选择输入。

## 参数搜索

`search.py` 接收由本次 `validate.py --save-raw` 生成的完整原始预测。它检查1920输入、来源、模型身份及逐文件完整性，使用全部验证输入进行评价。

候选范围为3种类别视图策略、2档支持匹配IoU、3档支持度下限、5档WBF IoU及2种Soft-NMS选择，共9×3×2×3×5×2=1620条类别曲线。按810条无Soft-NMS曲线、540条固定视图策略曲线、1620条完整联合曲线顺序选择；每阶段采用双初值、正反类别顺序、最多8次坐标扫描。阈值在真实分数事件上扫描，最终以完整预测重放核验计数和指标。搜索在上述候选范围内采用坐标优化。

最终 `refine_views.py` 固定所选模型和阈值，对前八类中最多两类的视图删除进行741项比较，第九类保留原视图。输出新的类别视图配置和全部验证预测。类别视图配置由同一批验证图像确定。

曲线生成采用CPU进程并行，`--workers` 设置并发数量；后续候选选择、完整重放和视图细化继续在CPU执行。GPU前向按 `--eval-devices` 分片。每阶段输出候选、保留决定、原始预测身份、曲线、选择轨迹和完整重放指标，最终权重及配置写入 `completion.json`。任何步骤失败则停止后续调用。

## 单独重新选择推理参数

```bash
/data/envs/steel-semifinal/bin/python validate.py --data /data/authorized/train   --output /data/results/search_inputs --devices 0,1,2,3 --save-raw
/data/envs/steel-semifinal/bin/python search.py --data /data/authorized/train   --validation-run /data/results/search_inputs/predict   --output /data/results/joint_search --workers 32
/data/envs/steel-semifinal/bin/python refine_views.py --search /data/results/joint_search   --output /data/results/category_views
```

对新权重执行此过程时，首次验证加入 `--weights`。新配置预测必须同时显式指定对应权重及 `--config`，防止权重与参数错配。完整训练流程不自动生成或上传赛事结果。

## 运行安排

完整流程中的基础验证用于形成候选，完整多视图验证与搜索用于决定实际交接模型及推理参数，两者承担不同作用。只按基础分选模可能损失最终效果；希望省去重复选模与搜索时，可直接使用已有的固定训练流程。CPU搜索阶段的进度查看、磁盘准备与中断接续见[运行注意与常见问题](TROUBLESHOOTING.md)。
