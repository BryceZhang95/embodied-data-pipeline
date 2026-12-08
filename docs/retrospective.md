# 五个数据集的代码复盘 · 2026-12-08

**共用了方法和部分代码，但没有共用一个可发布、可验收的版本。** RoboCOIN 的转换、v3 迁移和 mask 修复是多阶段工程。GM100 的生产脚本直接 import 了 RoboCOIN 工具中的 trim、check_target 和 episode_masks，同时另写了媒体和输出逻辑。211 将这些方法包装成适配器框架；29 上的 YAM 又从它派生。因此，改进一个窗口里的代码，并不能让其他作业得到修复。

## 当天实际查到什么

下表统计正式库的全部任务。ABC 和 YAM 仍在处理，仅选排序靠前、具有 PROCESS_COMPLETE 的 8 个中间单元。集数来自元数据；仅 AgiBot 的额外单任务复核读取了物理帧。每份证据给出目录、口径、规则命中数和一个具体单元。

| 数据集 | 核查单元 / 集 | 能复用的做法 | 与统一发布的差异及下一步 |
|---|---:|---|---|
| RoboCOIN · 29 | 814 / 183,216 | 原生命令优先、按组回退；保留双标注；相机校正与窗口已进入训练索引。边界零 mask 仅在完全匹配旧转换器模式时修复。 | 814 个任务均有两种标注文件。与完整 v2.0 对照时，814 个版本/时间轴声明不一致且缺 meta/video_timing，2 个还有腕部映射声明差异。优先验证 2.1-robocoin 的 physical_clock/query_time 到公共规范的对应关系，保留旧标注轨及原始数据。 [证据](evidence/robocoin.json) |
| GM100 · 29 | 300 / 46,019 | 输入压缩包 SHA 校验；媒体拼接核对包和集边界；用独立测量证实关节归零。 | 300 个任务均有 episodes.jsonl，均缺 subtasks.parquet、subtask_index 和 mask_language；缺完整时钟和部分动作语义。没有原生子任务段，只能登记空段与 -1。此前决定暂缓改 GM100，本轮只审计。 [证据](evidence/gm100.json) |
| AgiBot · 211 | 180 / 135,638 | 关节取下一帧实测绝对值；夹爪取当前原生命令并统一为 0 闭 1 开；腕部按逐集证据。发布时核回原生子任务。 | 180 个任务的 JSONL、词表和帧字段都已存在；180 个均缺标准位置的 meta/stats.json、完整时间字段和完整的 custom 语义。不能用 RoboCOIN 的参考系代填。示例 task_719 的 44 集训练台账和有效 mask 通过（43 train、1 validation），完整格式审计仍有差异。 [元数据](evidence/agibot.json) · [物理复核](evidence/agibot-task719-training.json) |
| ABC-130k · 211 | 抽查 8 / 180 | MCAP 多时钟对齐；原始 mask 全轴留证，有效采集区间决定排除。流式生成视频，并逐帧核对分辨率。 | 8 个中间单元都缺两种正式标注文件。原版适配器将 annotation.mcap 的段记入 QC；新适配器也把已对齐的段交给公共 writer。接生产前，拿确有标注的一集及一集空标注对照源 MCAP。 [证据](evidence/abc130k.json) |
| YAM · 29 | 抽查 8 / 2,166 | 视频按需等待；分片写入保留全局帧偏移；用发布方 episode 文本校正任务索引，受控模型及误差证据用于核实 FK。 | 8 个中间分片都缺标准标注文件。此版源 meta 只有 episodes/、info.json、modality.json 和 tasks.parquet；任务文本不能代替子任务。分片独立建的词表在合为任务时要按文本重映射，重建帧偏移和 QC 路径。当前旧合并器未切换。 [证据](evidence/yam.json) |

原始书面规范要求记录真实 PTS、窗口与 masked statistics。某个旧库能通过其 WAM 验收，与它能否逐项通过这一版完整格式验收是两个问题。全量元数据检查未重新解码上述三个正式库的全部视频，也未重放每个本体的物理证据。

## 代码盘点与归属

| 源位置 | 本次保留或合入的逻辑 |
|---|---|
| 29，/mnt/sfs_turbo/zhangqinchuan/code/qc_baseline/research/production_v21、migration_v3、unified_training_v3、mask55_release_20261204 | 保留现有生产目录及不可从发布数据重建的人工证据。历史关键入口已留文件指纹；边界零判定保留原始代码便于复查。[清单](lineage/robocoin/source-sha256.txt) |
| 29，同目录 lingbot_gm100/handoff_v1 与 dataset_handoff | 通用八项 QC 协议、pack、报告、数据库导出作为公共工具。GM100 的特定归零条件保留为案例，不能用一个 jerk 峰值代替命令和测速佐证。[清单](lineage/gm100/source-sha256.txt) |
| 211，/mnt/data/zhangqinchuan/dataset_pilot/standard55_pipeline 及其 tools/dataset_handoff/quality-control | 以实机版本为基础，包含本地旧快照缺失的 episode_masks.py、ABC 有效源区间、流式解码、分辨率校验。AgiBot 和 ABC 的本体及时间对齐代码在 adapters 内。 |
| 29，/mnt/sfs_turbo/zhangqinchuan/code/yam_production | 实机 SHA 比对表明 runner.py、tables.py、__main__.py 与 211 相同，engine.py、quality.py、__init__.py 已分叉。合并 prepare_video 和 first_index，同时保留 ABC 的 source_mask_window，YAM 的参考资产通过固定 SHA 校验。 |
| 历史 Unified55 v2.0 工具 | 转换器、manifest schema、独立验证器、实际读取器及原来的 16 项回归均纳入 format。子任务编码由两个写入入口共用，复杂数据借 finalize 进入同一正式 writer；保留每集 row group 和训练窗口。 |

**优先迁移顺序。** 正在处理的 ABC 和 YAM 先在新输出位置跑代表样本，再比较四个 55D 列、实际窗口、相机帧、子任务及排除原因。尤其要覆盖 YAM 分片合并、ABC 多时间轴和断点续跑。已发布的三个库先根据只读检查排出修复项，对照相关数据库缓存、训练清单和 OBS 清单；需要更改已发布内容时单独冻结新版本。本次没有迁移正在运行的服务，也没有修改任何已发布的数据、标志或数据库记录。
