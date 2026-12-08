# ABC、YAM 整库完成后的后处理

两个窗口继续使用原来的下载、转换、质检与合并服务。各库的旧流程写出整库完成回执后，在对应机器执行下方命令一次。可以在任何时候追加 `--check-only` 只检查是否就绪。该命令立即返回，调度器可以按退出码决定何时再次检查。

**ABC · 211**

~~~sh
cd /mnt/sfs_turbo/zhangqinchuan/code/embodied-data-pipeline-v0.1.2
/mnt/data/zhangqinchuan/envs/embodied-data-pipeline-v1/bin/python pipeline.py postprocess abc
~~~

**YAM · 29**

~~~sh
cd /mnt/sfs_turbo/zhangqinchuan/code/embodied-data-pipeline-v0.1.2
/mnt/sfs_turbo/public/apps/miniforge3/envs/cosmos-framework-py312/bin/python pipeline.py postprocess yam
~~~

| 库 | 后处理何时就绪 | 从哪里读取 |
|---|---|---|
| ABC | `processing-v3/PROCESS_COMPLETE.json` 已生成。核对旧版媒体策略、固定快照的 episode 清单、各单元对源集的唯一覆盖，以及总集数、总帧数和 mask 检查集数。 | 211 的 `/mnt/sfs/public/datasets/abc-130k`。按已完成单元读取，使用原 train / val 分组。固定快照清单和原始子任务标注仍需可读。 |
| YAM | `processed/yam/PROCESS_COMPLETE.json` 已生成。核对合并单元的集数、帧数、mask 检查集数及发布方清单中的原始帧数。 | 29 的 `/localfolder/public/datasets/yam`。直接读取旧作业最终合并的 `processed/yam`、其中引用的视频和固定的上游任务表。 |

**运行结果。** 默认候选目录是各自根目录下的 `postprocessed-v1/`，结构为 `standard_v3/<单元>`。旧数据用于只读输入。可通过 `--root` 指定同结构的旧数据根，通过 `--output` 指定独立候选目录。选择和视频同一文件系统可以复用支持硬链接的媒体；跨文件系统时需要预留复制空间。临时数值产物按单元生成，在单元处理结束时释放。

1. 完成回执缺失时，返回 `waiting_for_legacy_completion`（退出码 2）。此时不会创建候选目录。只读检查成功返回 `ready`（0）。
2. 就绪后，程序从旧产物恢复语言列、索引、训练窗口及逐集质检记录，回放物理 mask，生成统计，完整解码视频并验收。媒体、动作和窗口的复用依据见[真实数据对照](abc-yam-cutover.md)。成品及报告写入候选目录；数据库、OBS 与当前生产路径由后续交付步骤管理。
3. ABC 的有效夹爪超界时，该单元记为 `blocked`，报告列出 episode、state/action、左右侧、首个问题帧及次数。原值保留，其他单元继续处理。单元的格式验收与 episode 的训练资格分别记录。
4. 运行结束查看 `POSTPROCESS_REPORT.json`。所有单元均验收通过后，写 `POSTPROCESS_COMPLETE.json` 并以 0 退出。失败或待处理以 1 退出，输入回执损坏等启动错误直接在终端输出原因。训练使用各单元的 QC 台账与训练索引。
5. 中断后用相同命令、同一冻结输入与代码版本重试。已完成且与本次来源匹配的单元会核对回执与元数据后复用。ABC 从未完成单元继续；YAM 是一个合并单元，中断在该单元内时会重新执行该单元。输出目录锁避免两个窗口同时写入。改变冻结输入或处理规则时使用新的候选目录。
