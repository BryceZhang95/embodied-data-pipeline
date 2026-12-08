# 已处理数据怎么查

~~~bash
python pipeline.py audit /dataset/standard_v3/task
python pipeline.py audit --all --workers 4 /dataset/standard_v3 > /work/dataset-metadata.json
python pipeline.py audit --deep --training /dataset/standard_v3/task > /work/task-deep.json
~~~

退出 0 表示所选检查均通过，退出 1 表示发现差异。JSON 按路径、规则和 episode 给出证据。默认只读元数据，可先在千任务数据集中发现共性缺口。**元数据通过并不授予训练资格**。单任务可用 --ledger 指向外部的逐集 QC JSONL；账本位于集中数据库或压缩 QC 包时，先导出该任务的原始记录。

| 检查 | 核对什么 | 出错后从哪里找原因 |
|---|---|---|
| metadata | 正式目录形状、官方 episode 索引、子任务两种表示、info.features、custom 的字段来源以及正式 v2.0 的时间字段 | 查看 issues 中的键。历史方言的命名差异需要映射验证；避免直接改版本号。 |
| --deep | 物理行数/类型、可信维度、四元数与夹爪范围、真实时间掩码、每段区间与逐帧子任务、实际解码 PTS、抽帧读取；独立重算 state/action 的掩码统计；检查数据能独立搬走 | 先看 results[].readback，再定位有问题的 episode、分片或缺失声明；前置元数据不全时，后续校验可能无法执行。 |
| --training | 八项 QC 结构及准入理由；发布台账和官方/物理 episode ID 完整一致；可训练窗口的两列 mask 二值、恒定且配对 | results[].training 给出 train、validation、excluded 数量。最后一个观测帧不作为后继动作锚点。窗口外的源异常仍保留在 QC。缺乏相机或本体证据时，数据集的审核策略负责阻止训练。 |

**标准版本与训练策略分开看。** 此仓库沿用 [Unified55 历史 v2.0 正文](../format/README.md) 的完整交付约定，同时检查当前 WAM 使用的数据。RoboCOIN 的 2.1-robocoin 具有独立版本和时间字段；缺少 v2.0 的实际 PTS 文件不等于历史视频错误。规范中的 55 维允许缺槽；dual_pose、灵巧手维数、末端要求和首尾裁剪按该库已审核的发布策略解释。

已有结果修复时，先冻结当前版本、台账和失败单元。可以从源证据补回的字段重建同一份正式目录，在新位置抽样对照旧动作与 mask、逐帧标签和相机，并重新跑深检。证据不足的参考系和姿态不能用默认值补齐。对已注册或已经上传的库，切换路径、QC 版本和完成标志是单独的发布动作。

复现复盘中的计数可用 python scripts/check-layout.py /dataset/standard_v3。对正在处理的库运行 python scripts/check-layout.py /dataset/processing-v3 --sample-staged 8，只取已有转换回执的中间单元，不把缺少正式文件误报成已发布数据丢失。
