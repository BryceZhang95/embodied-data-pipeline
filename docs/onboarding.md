# 新数据集怎么接

下面的例子会创建两集，共 90 帧。两集共用一个视频，第一集有子任务文本，第二集存在一帧 mask 跳变。全过程只写新目录。

~~~sh
cd /mnt/sfs_turbo/zhangqinchuan/code/embodied-data-pipeline
demo=$(mktemp -d)
python standard55_pipeline/examples/make_fixture.py "$demo/source/u"
python -m standard55_pipeline --source "$demo/source" --output "$demo/work" --task u --source-revision fixture-v1 --adapter standard55_pipeline/adapters/example_npz.py
python pipeline.py finalize "$demo/work/u" examples/npz-profile.json "$demo/release" u
python pipeline.py audit --deep --training "$demo/release/standard_v3/u"
~~~

验收返回 2 集、90 帧。两集都保留，示例适配器将它们设为待人审；第二集额外带 episode_mask_not_constant。第一集第 2 至 8 帧的 subtask_index 为 0，第 9 帧回到 -1。mask_language 表示本帧的任务文本非空；空白子任务段可以同时有任务级指令。

## 替换示例适配器

1. 原生 MCAP、现成 v3、分片下载可分别参考 adapters 下的 abc_mcap.py、agibot.py、yam.py（目录在 standard55_pipeline 内）。实现 open_task(path) 返回 Task。每个 Episode 提供映射到 55D 的原始和发布表、源时钟上的相机区间、next_slots、动作证据、训练 split、排除理由及 language_record.action_config。支持源窗口裁剪和等待视频就绪；普通适配器可直接给出视频清单。
2. 在适配器内用源时钟把标注变成**发布集内帧号**。区间 [start_frame,end_frame) 必须有序、不重叠；确实无段时交 []。尚未找回源标注时失败并定位源文件。公共 writer 一处编码区间，写 JSONL、词表、逐帧索引，并检查已存在的物理语言列是否一致。
3. 按实际本体填写 profile。需给每组源字段、单位、owner、来源，腕部位姿还需参考系、参考点和旋转顺序。以 examples/npz-profile.json 为最小例；实际模板、时间和视频规则见 [格式规范](../format/README.md)。对混合动作说明哪些槽用原生命令、哪些用下一帧，保留 QC 的逐集证据。YAM 的 URDF 与发布方 episode 对照表从 YAM_REFERENCE_DIR 读取，其 SHA-256 在适配器内固定。
4. finalize 对已经算好的监督值只做保真发布。profile 使用 native 媒体、source/keep 动作以读取已准备的绝对目标；action 字段和逐集 QC 继续标记底层量的真实来源。它从磁盘逐集比对四个训练向量、帧号、子任务文本与 mask_language，重建相机路径、行组与训练窗口引用，再复核完整视频 PTS、实际抽帧和 mask。源 split 与训练 split 分开。当前 finalize 处理一个连续编号、从 0 开始的单元；含多来源划分或重新编号的输入应由适配器先提供稳定 ID 映射。已有历史 staging 若缺标注，应先恢复源证据。
5. 已有对齐的每集数值表和视频时，可直接执行 **python pipeline.py build manifest.json /path/to/dataset unit**。同一正式 writer 和深检生效。这个入口单独通过只说明格式可交付。需要交训练时额外提供 --ledger /path/to/episode-qc.jsonl，包含最终部署路径和该版本的真实逐集证据。并行适配器路径会自动生成、校验及携带该台账。

## 批量运行与交付

并行入口支持 --manifest（任务名 JSON 数组）、--ready-dir、--jobs、--video-workers。先跑一个包含缺测、跨段边界及实际相机的视频样本，验证动作与图像吻合，再做整库。每个任务先得到 PROCESS_COMPLETE.json；正式发布通过深检之后在 standard_v3/<unit> 下得到 SUCCESS.json，并保存 Git revision。原始相机人工定标、控制器定义和参考系来源需要独立证据。

OBS 使用已配置的 rclone。对冻结的正式目录运行 python handoff/obs/publish.py /dataset/standard_v3/unit obs:egodata/Pretrain/Dataset。中断可续传；标志包含相对路径和字节数，下载方可运行 python handoff/obs/download_ready.py obs:egodata/Pretrain/Dataset unit /download/standard_v3。旧 AgiBot 的 OBS 桶内视频复制属于该库的加速路径，已发布库维持原有标志。数据库操作见 handoff/database/README.md。
