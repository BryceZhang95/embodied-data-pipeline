# 具身数据处理与验收

新数据集从本仓库的适配器和发布入口开始。已有数据集先运行只读 audit。新任务按固定版本启动；各数据集的原始输入、工作区和发布数据独立存放。

| 现在要做什么 | 入口 |
|---|---|
| 接新数据集，走一遍能实际运行的示例 | [新库接入](docs/onboarding.md) |
| ABC / YAM 整库处理完成后，一次性后处理 | [后处理命令和完成判据](docs/postprocess.md) |
| 检查旧数据哪里不符合约定 | [验收口径及命令](docs/audit.md) |
| 看五个库以前是怎么做的，哪些经验已经合并 | [五库复盘及迁移次序](docs/retrospective.md) |
| 向数据库提交八项 QC，导出 train/validation | [数据库交接](handoff/database/README.md) |
| 多个窗口同时开发、升级生产版本 | [分支和版本管理](AGENTS.md) |

正式目录是 **standard_v3/任务名/**。子任务区间随集存入 meta/episodes.jsonl，词表在 meta/subtasks.parquet，逐帧索引在数据 Parquet。55D 语义登记在 **meta/info.json 的 custom**。独立 unified55.json 兼容历史读取，新发布无需生成。原始采集时钟、坐标系或动作来源缺少证据时，应在适配器中明确处理，不能靠标准化文件名解决。

流水线依次执行 **源数据适配 → 并行转换与逐集 QC → 正式格式写盘 → 从磁盘独立读回 → 按版本入库与导出**。OBS 在逐文件路径与长度验收后写 ready/standard_v3/任务名.json。分发标志与训练准入分别记录。数值异常、腕部翻转、夹爪换算、FK 推导、回退到下一帧构型等判定必须有本体依据；公共层不会替数据集选定这些语义。

开发环境使用 Python 3.12。可用 pip install -r format/tools/requirements.txt 安装基础依赖，运行 scripts/check.sh 做回归。ABC 适配器另需 mcap、mcap-protobuf-support、imageio-ffmpeg。数据库和 OBS 依赖在交接说明中列出。

[两台机器上的实际入口与解释器](docs/environments.md)

新库从大盘固定版本 `/mnt/sfs/public/code/embodied-data-pipeline-v0.1.3` 接入。视频初检同时保存实际时间戳；正式发布对原样复用的媒体校验内容摘要、相机与帧区间。复验范围、重试方法及实测见[新库接入](docs/onboarding.md)。
