# 分阶段接入和视频验收

新库请先看[统一入口与适配器指南](adapter.md)。下文的两步调用用于复现 v0.1.3 或需要分别调度转换和正式写出的场景。

下面的例子会创建两集，共 90 帧。两集共用一个视频，第一集有子任务文本，第二集存在一帧 mask 跳变。全过程只写新目录。

~~~sh
cd /mnt/sfs/public/code/embodied-data-pipeline-v0.1.3
demo=$(mktemp -d)
python standard55_pipeline/examples/make_fixture.py "$demo/source/u"
python -m standard55_pipeline --source "$demo/source" --output "$demo/work" --task u --source-revision fixture-v1 --adapter standard55_pipeline/adapters/example_npz.py
python pipeline.py finalize "$demo/work/u" examples/npz-profile.json "$demo/release" u
cat "$demo/release/standard_v3/u/SUCCESS.json"
~~~

发布回执记录 2 集、90 帧。两集都保留，示例适配器将它们设为待人审；第二集额外带 episode_mask_not_constant。第一集第 2 至 8 帧的 subtask_index 为 0，第 9 帧回到 -1。mask_language 表示本帧的任务文本非空；空白子任务段可以同时有任务级指令。

## 视频质检、发布和重试

并行适配器在首次完整解码时检查坏帧、尺寸、实际显示时间和时钟规律，同时保存每帧时间戳。相同源文件按内容 SHA-256 在同一固定版本工作目录下共用 `.video-qc-cache/`，并发任务使用文件锁。完成的单元在 `video-evidence/` 留下可独立使用的证据，完成回执绑定证据清单。缓存空间主要是每帧 8 字节的时间戳，另有每个文件的检查摘要。

`finalize` 对原样发布的 MP4（硬链接或逐字节复制）从质检证据生成最终时间戳表。发布前核对实际 MP4 和时间戳文件的 SHA-256，逐集对照 staging 的相机槽位、文件、帧偏移、区间长度与行数，并用正式读取器抽帧。动作、mask、训练窗口与台账照常从磁盘核对。重新封装、合并或编码后的媒体走输出完整解码；只有旧完成回执且缺少逐帧证据的单元沿用完整验证。独立取证或怀疑历史文件损坏时，可显式运行 `audit --deep --training` 强制重新解码。日常发布查看 `SUCCESS.json` 的 `media_verification`，其中 `reused_decode` 和 `decoded_here` 为最终验收复用或现场解码的文件数。

源适配阶段失败时，使用相同源版本、适配器和工作目录重试。失败任务重写数值行，完整且匹配的媒体证据按文件复用，尚未形成回执的视频重新解码。发布失败时对同一已完成的 staging 单元再执行 `finalize`，重建该单元的候选数据并重新验收。源适配器从 MCAP 抽取图像、重采样或生成新视频的费用单独计算。历史排除原因进入 QC 和索引；不存在的物理末帧仍会阻止该区间发布，不会因跳过重复解码而变为有效帧。

## 替换示例适配器

1. 原生 MCAP、现成 v3、分片下载可分别参考 adapters 下的 abc_mcap.py、agibot.py、yam.py（目录在 standard55_pipeline 内）。实现 open_task(path) 返回 Task。每个 Episode 提供映射到 55D 的原始和发布表、源时钟上的相机区间、next_slots、动作证据、训练 split、排除理由及 language_record.action_config。支持源窗口裁剪和等待视频就绪；普通适配器可直接给出视频清单。
2. 在适配器内用源时钟把标注变成**发布集内帧号**。区间 [start_frame,end_frame) 必须有序、不重叠；确实无段时交 []。尚未找回源标注时失败并定位源文件。公共 writer 一处编码区间，写 JSONL、词表、逐帧索引，并检查已存在的物理语言列是否一致。
3. 按实际本体填写 profile。需给每组源字段、单位、owner、来源，腕部位姿还需参考系、参考点和旋转顺序。以 examples/npz-profile.json 为最小例；实际模板、时间和视频规则见 [格式规范](../format/README.md)。对混合动作说明哪些槽用原生命令、哪些用下一帧，保留 QC 的逐集证据。YAM 的 URDF 与发布方 episode 对照表从 YAM_REFERENCE_DIR 读取，其 SHA-256 在适配器内固定。
4. finalize 对已经算好的监督值只做保真发布。profile 使用 native 媒体、source/keep 动作以读取已准备的绝对目标；action 字段和逐集 QC 继续标记底层量的真实来源。它从磁盘逐集比对四个训练向量、帧号、子任务文本与 mask_language，重建相机路径、行组与训练窗口引用，再复核完整视频 PTS、实际抽帧和 mask。源 split 与训练 split 分开。当前 finalize 处理一个连续编号、从 0 开始的单元；含多来源划分或重新编号的输入应由适配器先提供稳定 ID 映射。已有历史 staging 若缺标注，应先恢复源证据。
5. 已有对齐的每集数值表和视频时，可直接执行 **python pipeline.py build manifest.json /path/to/dataset unit**。同一正式 writer 和深检生效。这个入口单独通过只说明格式可交付。需要交训练时额外提供 --ledger /path/to/episode-qc.jsonl，包含最终部署路径和该版本的真实逐集证据。并行适配器路径会自动生成、校验及携带该台账。

## 批量运行与交付

并行入口支持 --manifest（任务名 JSON 数组）、--ready-dir、--jobs、--video-workers。先跑一个包含缺测、跨段边界及实际相机的视频样本，验证动作与图像吻合，再做整库。每个任务先得到 PROCESS_COMPLETE.json；正式发布通过深检之后在 standard_v3/<unit> 下得到 SUCCESS.json，并保存 Git revision。原始相机人工定标、控制器定义和参考系来源需要独立证据。

OBS 使用已配置的 rclone。对冻结的正式目录运行 python handoff/obs/publish.py /dataset/standard_v3/unit obs:egodata/Pretrain/Dataset。中断可续传；标志包含相对路径和字节数，下载方可运行 python handoff/obs/download_ready.py obs:egodata/Pretrain/Dataset unit /download/standard_v3。旧 AgiBot 的 OBS 桶内视频复制属于该库的加速路径，已发布库维持原有标志。数据库操作见 handoff/database/README.md。

## v0.1.3 真实任务验收

29 上从源读取 YAM “Fold the cloth”的连续三集 31748–31750，以及 ABC “put the screwdriver in the bin”的完整 `live_val` 单元。旧版固定为 `v0.1.2`。两版的输出目录独立。比较覆盖每行训练列、逐集 QC（部署路径单独核对）、窗口、训练索引和整条视频的 PTS，并用正式读取器读取每集首、中、尾的三路 RGB。

| 实测（秒） | 旧版转换与 QC | 新版转换与 QC | 旧版发布 | 新版发布 |
|---|---:|---:|---:|---:|
| YAM · 3 集，5,041 行 | 49.28 | 49.76 | 937.51 | 7.23 |
| ABC · 完整验证单元，1 集，132 行 | 14.90 | 8.99 | 8.84 | 5.93 |

YAM 的三路原始长视频共 169,958 帧。同一文件被三集引用时，完整解码次数按物理文件计算。新旧发布的训练行与三路相机抽读结果一致；31749 的视频区间告警继续排除该集。其余两集共有 3,293 个有效动作锚点。ABC 的相机语义待人工审核，该集继续排除。耗时为共享主机各一次实测，输出在本机临时盘；整库吞吐还取决于长视频共享程度、写入盘和并发数。

故障试验在 YAM 的三路视频写完质检证据后中断，旧版重试耗时 49.98 秒，三路视频各重新解码一次。新版重试重做该任务数值与 mask，4.62 秒完成，视频完整解码 0 次。另一次试验在候选时间戳中引入 0.1 毫秒偏差，新版拒绝发布；对原已完成的 staging 重试发布耗时 7.69 秒。[逐阶段计时、训练准入与故障回执](evidence/native-video-v013.json)
