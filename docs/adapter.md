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

## 复现已有库，先挑几集

**先确定输入层级。** 下表的六个入口都提供了 `Task.profile`，通常无需手写 `--profile`。已发布成品用[只读验收](audit.md)，此处需要源文件。抽样输出请放到全新的独立目录。

| `--adapter` | `--source` 与 `--task` 的组合 | 核心处理和限制 |
|---|---|---|
| [robocoin](../standard55_pipeline/adapters/robocoin.py) | 原始 v2.1 子库的上级目录，任务如 `AI2_Alphabot_2_pour_liquid`，子库内要有 `sample_manifest.json` 绑定仓库和 revision | 已审相机、SDK 四元数或分 state/action 确认的欧拉角、关节跟随与整集回退、分组补齐、原生子任务。详见[字段映射](../standard55_pipeline/adapters/robocoin_mapping.py) |
| [gm100](../standard55_pipeline/adapters/gm100.py) | `.work/source_v21` 和 `AgileX__BM-002`。源文件实际位于 `AgileX/BM-002` | AgileX、AgiBotG1、GalaxeaR1Pro 分本体校准夹爪和正运动学。优先读同级 `media_v3` 的 verified.json 与媒体，缺少缓存时读源视频 |
| [interndata_a1](../standard55_pipeline/adapters/interndata_a1.py) | `…/articulation_tasks/franka` 和 `close_the_washingmachine_left`。保持原有的任务组、本体、任务名三级 | 单臂左槽，四元数转 xyzw。[运动规则](../standard55_pipeline/adapters/intern_motion.py) 仅对原 30 Hz 快照使用 |
| [abc](../standard55_pipeline/adapters/abc.py) | `…/<revision>/data/train` 和任务名，或清单的父目录与清单文件名 | MCAP 主时钟、各臂基座 FK、连续对齐窗口和切断标注检查。安装 `mcap mcap-protobuf-support imageio-ffmpeg`。分开不同 split 和相机规格。旧 `abc_mcap` 只负责读取 |
| [agibot](../standard55_pipeline/adapters/agibot.py) | processed-v0 根目录和 `task_352`，可有原始 `canonical_55d` 层 | 使用 v0 夹爪本体清单、相机审核和腕部证据。关节下一帧实测，夹爪当前命令，保留逐帧子任务 |
| [yam](../standard55_pipeline/adapters/yam.py) | `…/source` 和 `yam`，同级 `…/receipts/objects.json` | 设置 `YAM_REFERENCE_DIR` 指向原 `ai2_yam.urdf` 和 `hf_episodes.parquet` 所在目录。按上游全局集号定位跨分片数据，读取前校验参考文件摘要 |

### RoboCOIN 的两份标注

主标注由源文件 `subtask_annotation` 和 `annotations/subtask_annotations.jsonl` 还原。复现第二份标注时，把 `ROBOCOIN_ANNOTATIONS_DIR` 指向已有的 `production_v21/annotations` 目录，文件名为 `<子库>.json`。也可以提供单库的 `annotations/roboatom.json`。输入是已对齐的索引，含 `current`、`historical`、`holds` 三组。仅写出当前版本且不在暂缓名单的记录，核对来源、版本、集号、帧数和区间。用原始观测帧号保存在 `meta/annotations/roboatom.jsonl`，不覆盖主词表。缺少附件时 QC 明示 `not_supplied`。同一路径更新附件时请更换 `--source-revision` 和输出目录。

### 一次抽样与对照

在仓库根目录使用以下示例。先给 `GMROOT` 指定已有 GM100 根目录，保留其中的 `.work`、`control` 和 `standard_v3`。输出写入临时目录。

```bash
sample=$(mktemp -d)
python pipeline.py run --adapter gm100 --source "$GMROOT/.work/source_v21" \
  --task AgileX__BM-002 --episodes 122 --dataset "$sample" --qc --jobs 1
python scripts/compare_samples.py "$sample/standard_v3/AgileX__BM-002" \
  "$GMROOT/standard_v3/AgileX__BM-002" \
  --ledger "$GMROOT/control/handoff-v1/human-reviewed/meta/episodes.parquet"
```

预期这集依然被 `confirmed_joint_feedback_zero` 排除。**成功复现排除也算匹配**。查看 JSON 的 `matched` 和 `samples[].difference`。任一逐值差异都会以非零状态退出。原库已有 `episode-qc.jsonl` 时省略 `--ledger`，RoboCOIN 需要原始 `episode_qc_export/build/episodes.parquet`，路径要与表内的 `lerobot_path` 一致。

- `--episodes` 只支持一个本地任务。传**原始整数集号**，用逗号分隔。ABC 用清单位置或按目录名排序后的位置，从 0 开始。历史 ABC 清单最少包含 `source`（revision 目录）、`split` 和 `episodes`（相对该目录的 MCAP 路径列表）。结果以 UUID 对比，忽略旧清单里媒体输出路径。
- 新适配器要支持抽样，请实现 `open_task(path, subset=None)`。收到集合后先限定读取范围，保留原集号与顺序，返回的 `Task.lengths` 必须与请求完全相同。公共层连续编号并保留 `source_episode_id`。缺少抽样支持会提前报错。共享视频或 Parquet 分片可能包含相邻集，质检只提交选中集。
- 变更抽样清单需更换输出目录。抽样禁止 `--publish`。GM100 的 G1 若缺少稳定开度依据，RoboCOIN 若缺少同任务对照，单集判定可能与整库不同。需要时在同一次抽样里补选几集同任务的参考动作。
- 质检的 `Episode.training_window` 使用左闭右开帧号。默认检查整集 mask。只有明确支持连续区间恢复时才使用 `masks_in_window=True`，同时检查区间内源与成品 mask，区间外异常另存。运动专项检查可提供 `motion_check(lo, hi)` 返回证据和附加排除原因，不能撤销完整性错误。

[真实样本回归与已知差异](six-dataset-regression.md) · [历史处理记录](retrospective.md)
