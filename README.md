# 具身数据处理与验收

**接一个新库，写一个适配器，运行 `python pipeline.py run`。** 本地已有数据实现 `open_task`，需要下载时再实现 `download_task`。默认生成本地 `standard_v3/<任务>/`。逐集质检和 OBS 分发分别用 `--qc`、`--publish` 开启，数据库登记单独操作。

~~~sh
# 在当前检出根目录使用 Python 3.12
python -m pip install -r format/tools/requirements.txt
demo=$(mktemp -d)
python standard55_pipeline/examples/make_fixture.py "$demo/source/pick"
python pipeline.py run --adapter standard55_pipeline/adapters/example_raw.py \
  --source "$demo/source" --dataset "$demo/result" --qc
cat "$demo/result/standard_v3/pick/SUCCESS.json"
~~~

本例读取六个关节的角度和夹爪宽度。公共层转换单位，按适配器声明组合下一帧关节与当前夹爪指令。两集共 90 个观测，得到 **88 行有目标的数据**。完整接入方法、远端下载和故障重试见[适配器指南](docs/adapter.md)。

| 现在要做什么 | 入口 |
|---|---|
| 抽几集对照旧版，检查是否有偏差 | [六库输入目录及命令](docs/adapter.md#复现已有库先挑几集) · [回归结果](docs/six-dataset-regression.md) |
| 写新适配器，使用统一入口 | [适配器指南](docs/adapter.md) · [最小原始数据示例](standard55_pipeline/adapters/example_raw.py) |
| 维护分开运行的转换与验收作业 | [分阶段入口和视频复用](docs/onboarding.md) |
| ABC / YAM 整库处理完成后，一次性后处理 | [后处理命令和完成判据](docs/postprocess.md) |
| 检查旧数据哪里不符合约定 | [验收口径及命令](docs/audit.md) |
| 看五个库以前是怎么做的，哪些经验已经合并 | [五库复盘及迁移次序](docs/retrospective.md) |
| 向数据库提交八项 QC，导出 train/validation | [数据库交接](handoff/database/README.md) |
| 多个窗口同时开发、升级生产版本 | [分支和版本管理](AGENTS.md) |

正式目录是 **standard_v3/任务名/**。子任务区间随集存入 meta/episodes.jsonl，词表在 meta/subtasks.parquet，逐帧索引在数据 Parquet。55D 语义登记在 **meta/info.json 的 custom**。独立 unified55.json 兼容历史读取，新发布无需生成。原始采集时钟、坐标系或动作来源缺少证据时，应在适配器中明确处理，不能靠标准化文件名解决。

| 职责 | 代码入口 |
|---|---|
| 选择本地源或按任务下载、并发调度、失败重试 | [workflow](standard55_pipeline/workflow.py) · [ingest](standard55_pipeline/ingest.py) · [runner](standard55_pipeline/runner.py) |
| 数据集特有的字段、相机、标注、控制器语义 | [adapters](standard55_pipeline/adapters/) |
| 55D 映射、视频时间戳、逐集写入 | [transform](standard55_pipeline/transform.py) · [engine](standard55_pipeline/engine.py) |
| 计算质检指标、决定准入、落盘后核对 mask | [quality](standard55_pipeline/quality.py) · [decision](standard55_pipeline/decision.py) |
| 生成正式格式、读回比对、可选分发 | [build](release/build.py) · [staged](release/staged.py) · [OBS](handoff/obs/publish.py) |

开发环境使用 Python 3.12。可用 pip install -r format/tools/requirements.txt 安装基础依赖，运行 scripts/check.sh 做回归。ABC 适配器另需 mcap、mcap-protobuf-support、imageio-ffmpeg。数据库和 OBS 依赖在交接说明中列出。

[两台机器上的实际入口与解释器](docs/environments.md)

本页的 `run` 入口需要包含本次改动的检出。共享盘原有 `v0.1.3` 继续按原命令运行。原样复用的视频在首次完整解码时记录 PTS，正式写出核对内容摘要、相机和帧区间。详见[视频验证与重试](docs/onboarding.md)。
