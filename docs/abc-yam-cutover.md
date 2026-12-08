# ABC 和 YAM 如何从旧作业切换

2026-12-08 用真实数据验证。ABC 在 211 读原始 MCAP，YAM 在 29 读源 Parquet、发布方任务表和原视频。每个样本同时对照旧转换结果、从源重算的结果和复用旧 checkpoint 的结果。工作目录与生产分离。下面的命令用于写**新的候选目录**。

## 已验证的范围

| 样本（旧 episode ID） | 发布帧数 | 集内训练窗口 | 子任务 | 训练判定 |
|---|---:|---|---|---|
| ABC · clip_the_socks_to_the_hanger · 11 | 1,227 | [0, 1227) | 原生 11 段覆盖全部帧 | 相机语义待审、双腕位姿不全 |
| ABC · build_the_wood_block_tower · 2 | 1,716 | [0, 1716) | 源快照无标注，整集索引 -1 | 相机语义待审 |
| 同一 ABC 单元 · 0 | 540 | [0, 540) | 源快照无标注 | 相机语义待审，另有有效夹爪 state 越界，正式发布拒绝 |
| **YAM · spell out CVPR · 全部 30 集** | **49,522** | 逐集独立核对 | 有任务文本，无子任务 | **30 集保留** |
| YAM · spell out RSS · 323（分片 000） | 1,098 | [0, 1098) | 有任务文本，无子任务 | 保留 |
| YAM · spell out RSS · 344（分片 001） | 885 | [29, 852) | 有任务文本，无子任务 | 保留 |

四个 55D 列按全部帧、全部槽位比对，包含被屏蔽的值。ABC 样本和 YAM 的 RSS 边界样本从每路相机各自的物理帧偏移开始解码，逐帧比较 RGB 字节和相对 PTS。完整 CVPR 任务则逐文件比较原视频和输出视频的 SHA-256，同时逐集比对三路物理帧偏移和行数，发布时再对完整视频解码。训练判定还核对 split、排除原因和有效动作锚点数。ABC 的子任务从固定快照的 annotation.mcap 消息时间重新投到实际发布帧，比较每帧文本。无标注通过固定清单核实。YAM 核对 top、left、right 的源视频文件和起点、上游任务文本，以及跨分片的行号。源清单中 spell out CVPR 恰好跨两个分片，001 有 20 集，003 有 10 集。对全部 30 集从原始行重新计算 55D 和窗口，并与旧行组、合并输出逐帧对照。spell out RSS 是额外的边界试验，该任务全库共有 76 集、跨 3 个分片，这里选其中 2 集做逐像素验证。[逐项证据](evidence/abc-yam-parity.json)

完整任务发布后，读取器在全局第 30,573 帧读到源集 419 的最后一帧（集内 1,469），在第 30,574 帧读到源集 800 的第 0 帧。两处都实际读出了头、左腕、右腕。

实机样本可在 211 的 `/mnt/data/zhangqinchuan/parity-1208/verified-output/standard_v3/{with,control}` 和 29 的 `/tmp/standard55-parity-1208/complete-task-release/standard_v3/spell_out_CVPR` 查看。29 的 /tmp 属于试验空间，长期证据保存在仓库。

## 两个窗口都使用同一个版本

使用个人私库的 v0.1.1，在各自独立的只读版本工作区运行。共享 checkout 仍可供其它作业读取。新版本会将原始 episode 身份同步写入 episodes.jsonl 和 unified_train_index.jsonl。独立试验中，局部编号 0、1 对应 YAM 原集 323、344。全量 YAM 的原集顺序保持。

~~~sh
repo=/mnt/sfs_turbo/zhangqinchuan/code/embodied-data-pipeline-v0.1.1
cd "$repo"
git describe --exact-match --tags HEAD
~~~

**ABC 窗口（211）。** 继续使用现有下载器和固定源清单。切换处理时，以一个已完成单元为界，冻结旧回执，只给新 worker 分配尚未领取的单元。新任务的 manifest 必须把 media 指到本轮独立缓存。用公共仓库的 abc_mcap.py 和标准写入器，既有的 source-mask、时钟及 480 高等比视频规则继续生效。

~~~sh
py=/mnt/data/zhangqinchuan/envs/embodied-data-pipeline-v1/bin/python
abc=/mnt/sfs/public/datasets/abc-130k
work="$abc/work-v0.1.1"
candidate="$abc/candidate-v0.1.1"
rev=d4c79f5aecb902f3157e6139661cb1b0b2a36689
# units 是含有独立 media 路径的 manifest 目录；unit 是其中一个就绪文件名
"$py" -m standard55_pipeline --adapter standard55_pipeline/adapters/abc_mcap.py \
  --source "$units" --task "$unit" --source-revision "$rev" --output "$work/new"
"$py" pipeline.py finalize "$work/new/$unit" examples/profiles/abc-train.json "$candidate" "$unit"
~~~

**ABC 已完成单元。** 先在旧 checkpoint 上扫描有监督的夹爪，再从旧行组、训练窗口和原生标注恢复标准产物。下面的 unit 是 train 单元。validation 需要与实际源 split 对应的 profile，并另做一个 validation 样本验收。确认源清单、旧 QC 与原生标注一致后，可复用视频、55D 和审核结论。

~~~sh
abc=/mnt/sfs/public/datasets/abc-130k
old="$abc/processing-v3/$unit"
"$py" scripts/check_gripper_range.py "$old"
"$py" scripts/recover_checkpoint.py --abc-manifest "$abc/standard55-work/$rev/units/$unit" \
  --abc-inventory /mnt/data/zhangqinchuan/dataset_pilot/inputs/sources.jsonl.gz \
  --work "$work/recovered/$unit" "$old"
"$py" pipeline.py finalize "$work/recovered/$unit" examples/profiles/abc-train.json "$candidate" "$unit"
~~~

**YAM 窗口（29）。** 现有生产按源分片保存可恢复的 .yam-parts。最省改动的切换点是当前分片写完之后。冻结已完成的旧分片，把未领取的分片交给公共 runner，写入单独的 new-parts。下载和参考资产继续使用原来的位置。即使旧调度器已经生成合并目录，也从分片读取训练证据。待分片齐全，从两处各选唯一的已完成版本，按源顺序聚合，再走 finalize。它会对照固定 SHA 的上游集清单，检查各分片覆盖、任务文字、行组和相机偏移，统一任务词表，重新生成全局帧号、训练索引、对应的 QC 路径及必要的语言列。全量入口遇到漏集、重复集或错序会退出。--episodes 只用于独立试验，全量调用省略。独立试验在隔离目录中运行，以旧发布版和 v0.1.1 候选源码执行。试验 profile 使用 real-parity 名称；接入示例使用稳定的 profile_id。正式作业使用上方固定 tag，回执记录可追溯的提交号。

~~~sh
py=/mnt/sfs_turbo/public/apps/miniforge3/envs/cosmos-framework-py312/bin/python
yam=/localfolder/public/datasets/yam
work="$yam/work-v0.1.1"
candidate="$yam/candidate-v0.1.1"
refs=/mnt/sfs_turbo/zhangqinchuan/code/yam_production
export YAM_REFERENCE_DIR="$refs"
mkdir -p "$work/jobs"
# 示例为源 data/chunk-000/file-003.parquet。仅在该分片尚未交付时投递。
echo '{"kind":"yam_v0_data_shard","source":"/localfolder/public/datasets/yam/source/yam","data_chunk_index":0,"data_file_index":3}' > "$work/jobs/003"
"$py" -m standard55_pipeline --adapter standard55_pipeline/adapters/yam.py \
  --source "$work/jobs" --task 003 --source-revision yam_processed_v0 --output "$work/new-parts"
# parts 是 Bash 数组，按源分片顺序列出已冻结的旧、新 checkpoint。每个分片只出现一次。
# 如果旧版已完成全部分片，直接用 parts=("$yam"/.yam-parts/[0-9][0-9][0-9])。
"$py" scripts/recover_checkpoint.py --yam-references "$refs" --work "$work/yam" "${parts[@]}"
"$py" pipeline.py finalize "$work/yam" examples/profiles/yam-train.json "$candidate" yam
~~~

复核一个具体集时，运行下面的命令。old 是旧 checkpoint 目录，new 是含 meta/、data/ 和 videos/ 的正式单元。两个 ID 分别使用各自的集内编号。

~~~sh
"$py" scripts/compare_checkpoint.py "$old" "$new" --before-id "$old_id" --after-id "$new_id"
~~~

两边的 candidate、work 均指新的绝对路径，预留 Parquet 及正式媒体空间。在能硬链接的同一文件系统发布，可复用媒体字节；跨文件系统可能复制整个 MP4。正式单元通过后有 SUCCESS.json。训练仍按 episode-qc.jsonl 的 is_trainable 和训练索引取数，不能用文件存在或 PROCESS_COMPLETE 判定可训练。切换正式数据库、OBS、服务或清理旧文件是后续部署动作。

## 哪些部分需要重跑

| 检查结果 | 最小处理范围 |
|---|---|
| 旧动作、两份 mask、相机与窗口合格；缺 episodes.jsonl、子任务词表或帧字段 | 复用旧数值和视频，补语言字段，重写承载新列的 Parquet，重建 PTS、统计、训练索引与发布回执。ABC 按原标注绝对时钟回填；YAM v0 保留任务文本，子任务 -1。 |
| ABC 旧视频不符合当前等比 480 高、视频文件有损坏，或相机帧对不上 | 定位到角色、片段后重建相应媒体和 PTS，复核帧配对。只有发布帧网格或覆盖边界也发生变化时，才联动重算对应数值行、窗口和标注。 |
| 夹爪有效槽越界、动作/位姿规则改变，或缺少可复核的数值证据 | 暂停该单元发布。源证据充分时只修受影响集和字段，再核对目标、mask、统计及 QC；单纯重跑旧算法会重现越界。相机视频可复用。 |
| 旧 QC 已明确排除，例如集内 mask 变化或相机语义待审 | 保留原因和排除状态。补齐文件不会解除排除。源数据正确且仅缺人工相机结论时，审核完成后更新相机映射、QC 和训练索引。 |
| 回执缺失、索引错位、重复集、快照不一致 | 先从可验证的原始行组重建索引；无法建立唯一对应关系时重跑对应单元或源分片。 |

完整单元回放还验证了 ABC 31 集的 84,663 帧和 YAM 605 集的 1,279,787 帧。两边四个 55D 列、任务文本、训练判定和窗口均与旧结果一致，媒体复用的是相同物理文件与相同帧偏移。这一层检查复用依据，逐像素深检的样本范围见上表。ABC 保留 287 段真实标注，原先不可训练的 31 集维持排除；YAM 605 集均保持可训练。

ABC 两个旧单元的夹爪专项检查覆盖 31 集，积木塔单元的 0、1、4、5、8、9、11 共 7 集存在有效 state 越界，两个单元均未发现有效 action 越界。0 号集第 14 帧的原始 /right-ee-state 为 1.0001812008850235。另 24 集通过这项检查。YAM 两个完整分片共 605 集通过夹爪范围检查，两份原回执的发布 mask 失败数都为 0。这些数字的分母分别是已扫描的单元，整库比例尚未测定。明确有效越界的处理规则前，保留原始值与失败证据。
