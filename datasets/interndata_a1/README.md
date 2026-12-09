# InternData-A1 接入记录

175 上的输入为 ModelScope 的 `antonia0330/InternData-A1`。发布方已为 OpenWAM 整理过这份仿真数据。固定 revision 为 `cec6142756c4ce2087db7a11a890a683a9a371f3`，244 个归档，1,389,750,615,363 字节。README 报告 271,100,392 帧、30 fps、2,510.19 小时。公共核心使用 `v0.1.3 / 690b788`，所有数据在大盘 `/mnt/sfs/public/datasets/interndata-a1`。

## 运行顺序

1. `download.py` 从固定 Git 树中的 LFS 指针取大小和 SHA-256，16 路断点下载。只有校验通过才原子写入 `control/downloaded`。源清单保存在 `control/inventory.json`。
2. `unpack.py` 从已校验的包并发解压，拒绝路径越界、软链接、设备等非普通成员，最后写 `EXTRACTED.json`。每个任务分片独立保留源身份。
3. `adapter.py` 提供源行、动作、相机和元数据。 `process.py` 使用公共 `write_task` 做质检，再用公共 `pipeline.build` 发布到候选区。源视频保留原分辨率、编码和时间轴，完整解码一次，发布时按每集每相机检查文件身份、PTS 和帧区间。更换审核规则时须新建版本并显式迁移；勿移动候选所依赖的原始视频。
4. `parity.py` 从源 Parquet 的物理行独立重读每一集，对照训练列、mask、四元数旋转、夹爪、窗口以及相机源文件和起始帧。在每个任务的首、中、尾集对各视角各抽一帧，逐像素回对。窗口的裁剪使用与训练相同的定义。 `control/passed` 是本次比对的回执。
5. `metadata.py` 核实元数据记录了单/双臂布局和动作来源。早期试跑的元数据以原始 manifest 哈希为前提，重建新 manifest、更新说明和哈希，全程无需解码视频或重写训练数组。 `control/qualified` 对应已完成这步的候选。逐集最终以 `episode-qc.jsonl` 内的 `is_trainable` 和训练索引为准。
6. `control/progress.json` 与 `progress.jsonl` 每分钟记录已接收字节（含未校验部分）、校验包、解包、任务和集数等。 `control/issues` 的记录需结合 `passed` 判断是否已恢复。全量结束还需核对源帧总数、分本体排除原因及夹爪型号等语义证据。

## 数据契约

- 双臂按源 left/right 写入对应槽位；Franka 候选把唯一臂与腕相机放在右侧，左侧屏蔽。该约定不代表源有物理左右标签。头部使用 `images.rgb.head`，腕部使用 `images.rgb.hand[_left|_right]`。源相机内外参透传。
- 读取每侧关节绝对弧度、`ee_to_*armbase_pose` 的米制位置和源 WXYZ 四元数。55D 改排成 XYZW。TCP 到机身、EE 到机身等等保留原列。维度按本体实际关节数量填充，空侧和未提供的槽位 mask=0。
- 使用发布版 `actions.*` 的绝对目标；`master_actions.*` 仅作为源数据保留。在各本体完整样本中独立测量当前 action 与下一帧 state 的一致性，不跨集。发布版提供动作列不能证明这些列就是下发到控制器的原始指令。若一侧运动关节逐帧复制当前 state，整集改用下一帧绝对 state，去掉无后继的末帧，记录在逐集 QC。可训练目标使用成对的 state/action mask。
- 夹爪读位置、归一化为 0 闭 1 开。已知源开端值分别是 Lift-2 0.088、Split Aloha 0.1、Genie1 5.74。Franka 有 0.08 和 1 两种量程；当前通过整任务源统计是否达对应开端匹配，无法匹配的任务进入问题队列。这是型号推断，部分张开或跨型号混合时应回到资产配置/夹爪画面核验。动作列中恒零的 openness 不作为目标。
- 源只有任务文本时保留任务词表，子任务为空、帧索引 -1。发现新的分段结构时停止相应任务，由适配器显式接入。平滑度、jerk 走公共评分；具体排除原因及 mask 回读证据保存在逐集 QC。
- 产物直接存放在 `interndata-a1/standard_v3/<类别>--<本体>--<任务分片>`。每集的训练资格和排除依据记录在任务目录内的 `episode-qc.jsonl`。

## 对照及恢复

`compare.py` 对同一 Lift-2 任务分别运行 v0.1.2 和 v0.1.3，使用相同源、适配器与视频并发，分别建立独立工作区。对照全部训练 Parquet 列、QC（忽略两个输出目录的路径）、相机及窗口索引和子任务。两轮都读源数据做独立比对。速度来自同机与批作业并行的实测，发布阶段可以复用完整解码证据。 `semantics.py` 逐本体读取一整个任务，对跨步动作进行独立数值检查。 `visual_check.py` 导出四种本体相同时刻的相机样图。

175 使用 `interndata-a1-{download,unpack,process,metadata,progress}` 服务。进程重启按下载回执、解压回执、任务 staging、最终发布回执和独立校验回执恢复。质检、发布、独立核对是不同阶段：发布失败复用已完成 staging，核对失败只重做核对。修改规则后不要直接沿用旧回执。重建服务时，系统 Python 负责下载解压，转换与验收使用 `/opt/yam-postprocess-v012/venv/bin/python`，从大盘固定核心检出加载公共库。

`process-extra` 在 175 上从队列另一端再并发处理六个任务，按任务文件锁避开重复转换。`closeout.py` 在全库完成时核对清单、SHA、源身份、源帧数、逐集结果、各本体时长及排除原因，写 `control/closeout.json`。排除原因可多选，不能直接把各原因计数相加作为集数。
