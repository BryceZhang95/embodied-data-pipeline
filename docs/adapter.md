# 用一个适配器接新库

**一个任务输出一个独立的 `standard_v3/<任务>/`。** 适配器负责解释原始数据。流水线负责并发、55D 公共换算、视频时间轴、子任务、写盘、验收和可选的逐集质检、OBS 上传。

## 先跑通一个小样本

从本次检出的仓库根目录启动，使用 Python 3.12。输出根目录和原始任务根目录分开。

~~~sh
python -m pip install -r format/tools/requirements.txt
demo=$(mktemp -d)
python standard55_pipeline/examples/make_fixture.py "$demo/source/pick"
python pipeline.py run --source "$demo/source" --dataset "$demo/result" \
  --adapter standard55_pipeline/adapters/example_raw.py --source-revision fixture-v1 --qc
unit="$demo/result/standard_v3/pick"
cat "$unit/SUCCESS.json"
python pipeline.py audit "$unit" --training
~~~

本例有两集，各 45 帧，使用同一条头部视频。关节目标取下一帧实测值，夹爪用当前帧指令。每集的最后一次观测只提供目标，成品共 **88 帧**。回执应为 `episodes=2`、`frames=88`、`episode_qc=checked`，首次写出复用 1 份视频证据。训练资格逐集看 `episode-qc.jsonl`。

## 接自己的数据

从 [example_raw.py](../standard55_pipeline/adapters/example_raw.py) 复制一份。可以放在项目外，通过 `--adapter /path/to/mine.py` 指定，无需修改注册表或调度器。只运行可信的适配器代码。

| 入口 | 什么时候实现 | 约定 |
|---|---|---|
| `open_task(path) -> Task` | 必须 | 输入是本地的单个任务路径，返回文件清单、格式声明和逐集迭代器 |
| `download_task(remote, task, destination)` | 需要自动下载 | 将选中任务完整写进传入的空目录。目录本身就是任务根，失败直接抛错。下载结束后共用同一个 `open_task` |
| `list_tasks(source)` | 可选 | 返回唯一任务名。输入是本地根 Path 或远端标识字符串。未实现时本地枚举直接子目录，远端用 `--task` 或 `--manifest` |

**本地源**的 `--source` 指到任务的上一层。例如 `/raw/pick` 对应 `--source /raw --task pick`。

~~~sh
python pipeline.py run --adapter /code/mine.py --source /raw --task pick \
  --source-revision snapshot-1 --dataset /datasets/mydata
~~~

**远端源**的仓库 ID、对象前缀或 URL 由适配器解释。公开 HTTP 文件可用 [download_file](../standard55_pipeline/ingest.py) 流式下载并校验 SHA-256。ModelScope、OBS 等需要 SDK 时，在适配器中调用相应 SDK，固定版本，凭据保留在机器上。参考 [HTTP 示例](../standard55_pipeline/adapters/example_npz.py)。远端示例需要实现对应下载逻辑。

~~~sh
python pipeline.py run --adapter /code/mine.py --remote org/dataset --manifest tasks.json \
  --source-revision snapshot-1 --dataset /datasets/mydata-qc --qc --jobs 2 --video-workers 3
~~~

`tasks.json` 是任务名数组，例如 `["pick", "place"]`。也可重复给 `--task`。每个任务独立经历下载、转换和验收，`--jobs` 控制并行任务数，`--video-workers` 控制每个任务的视频线程数。无需等整库下载完。

## 适配器内需要确认的事

1. **本体和时间轴**。用 [standard_info](../standard55_pipeline/tables.py) 声明源帧数、相机和帧率。任务内集号从 0 连续编号，源 ID 可在 `Episode.metadata` 保留。跨本体、跨源 split 或相机规格不兼容时拆成不同任务。先把图像、观测、指令对到同一时钟。
2. **动作和 mask**。用 [profile_for 和 map_episode](../standard55_pipeline/transform.py) 声明实测列、原生命令和要取下一帧的槽位组。示例把关节度数转成弧度、0–80 mm 开度转为 0 闭 1 开、闭合指令转为开度。参数要来自实际控制器，不能按每集极值缩放。只在具备坐标系、旋转约定或可信运动学模型时填末端位姿。复杂资料可以直接构造 [Episode](../standard55_pipeline/__init__.py)，保留源表、输出表和 `next_slots`。
3. **图像与标注**。`View` 使用源视频文件内的秒数区间 `[start, stop)`，角色按实物核对。子任务区间 `[start_frame, end_frame)` 使用输出集内帧号。段包含 `action_text`，按时间排序且不重叠。确认无标注传 `[]`，标注读取失败应报错。
4. **训练准入**。已经确认的分配写进 `Episode.split`，未完成审核保持 `None`，已知的排除理由写进 `reasons`。默认的相机、夹爪证据字段只作记录，不能依赖它们自动拦截。按需启用双臂完整位姿或腕部突跳检查。通用运动分数不自动排除。专项规则放在本库适配器里。
5. **交回公共层**。返回 `Task(info, tasks, lengths, videos, episodes, profile=profile)`。用迭代器按集读，避免整库驻留内存。源视频可事先列出，逐集生成时传 `videos=None`。也可用 `--profile file.json` 指定已核准的[语义声明](../format/README.md)，该参数优先于 `Task.profile`。

## 哪些步骤会运行

| 选项 | 输出和含义 |
|---|---|
| 默认 | 写本地 `standard_v3/<任务>/`，核对帧、四个 55D 向量、标注、相机区间和视频时间戳。`SUCCESS.json` 记录 `episode_qc=skipped`，不生成训练资格和窗口 |
| `--qc` | 计算完整性、相机、窗口、腕部位姿、动作目标、运动、执行器、标注八项证据，读回 mask。生成 `episode-qc.jsonl` 和 `meta/unified_train_index.jsonl`。被排除集仍保留，按 `is_trainable` 筛选 |
| `--publish obs:bucket/release` | 用已配置的 rclone 发布到新前缀。逐文件路径和长度核对成功后，最后写 `ready/standard_v3/<任务>.json`。可以独立于 `--qc` 开启，ready 只代表可以下载 |
| [数据库交接](../handoff/database/README.md) | 仅使用带 QC 且完成审核的冻结版本。登记、提交和导出独立执行，`run` 不写数据库 |

成品的 55D 定义在 `meta/info.json` 的 `custom`。子任务同时写 `meta/episodes.jsonl`、`meta/subtasks.parquet` 和逐帧 `subtask_index`，无段位置为 -1。每维数据统计在 `meta/stats.json`。格式验收始终执行，原样复用的同一视频首次完整解码时记录 PTS，写出阶段校验摘要与逐集映射。

## 失败后从哪里接着做

- 查看 `<数据集>/.pipeline/errors/<任务>.json`，修复后原命令重试。已完成且回执匹配的本地成品跳过。转换失败复用已完成的任务下载和有效视频证据，正式写出失败复用已完成的暂存结果。未完整下载的任务重新下载。
- 本地成功后清理该任务的私有下载与暂存，不删除本地输入。上传失败仍保留成品，重试时对存量成品独立深检后续传，可能重新解码。首次随转换发布复用同一次验收。
- 使用不可变的源快照并显式传 `--source-revision`。流水线不扫描全部源文件来识别同路径内容变化。版本、源、适配器、语义声明或 QC 模式变化时，使用新输出根目录，避免复用旧结果。不要将工作目录放在 Git 检出里。

## 可以参考的真实适配器

| 数据集 | 参考范围 |
|---|---|
| [InternData-A1](../standard55_pipeline/adapters/interndata_a1.py) | 解包后以本体目录为 `--source`，按任务读。单臂用左槽，保留原始数值列。未接入历史人工确认的仿真专项排除表，训练保持待准入 |
| [ABC](../standard55_pipeline/adapters/abc_mcap.py) · [YAM](../standard55_pipeline/adapters/yam.py) | MCAP 多时钟与流式视频、分片和运动学。需要各自资料和匹配的 [profile](../examples/profiles/)，注意源 ID 和 split |
| [AgiBot](../standard55_pipeline/adapters/agibot.py) | 旧版 v0 数据、夹爪和手腕逐字段动作来源。依赖既有清单和审核证据，使用时还需提供匹配的 profile |

RoboCOIN、GM100 的历史处理记录在[复盘](retrospective.md)，目前没有等价的全流程新适配器。已有成品先做[只读验收](audit.md)。旧作业继续使用[分阶段入口](onboarding.md)。
