# 从发布单元到数据库

1. 冻结正式根路径和 episode ID。管理方完成数据集登记，lerobot_path 必须能在训练机器上解析。
2. 每集一条 QC JSONL，包含八项 qc_results、is_trainable、effector_type、split 和 exclusion_reasons。被排除的集也进入台账。先用仓库根目录的 pipeline.py audit --deep --training 核对发布数据并留存报告。
3. 使用 tools/dataset_handoff/quality-control/pack.py 将冻结 JSONL 打包。复制 example/ 并填写数据集名称、版本、QC 包、WAM 父配置与划分。按最终窗口、mask 和训练动作编码配置训练归一化。meta/stats.json 是数据本身的逐维统计。
4. 配置外部 DATAINFRA_READER_CONFIG、DATAINFRA_CONFIG，安装本目录 requirements.txt。从本目录执行下列命令。向生产库提交须使用同一份已验收、已授权的冻结输入。

~~~sh
python pipeline.py preflight /work/my/config.json --env test_env
python pipeline.py submit /work/my/config.json --env test_env
python pipeline.py verify /work/my/config.json --env test_env
python pipeline.py export /work/my/config.json --env test_env --output /work/my/split-v1
python export_episodes.py /work/my/config.json --env test_env --where '{"effector_type":"gripper"}' --output /work/my/gripper-v1
~~~

按数据库内每个根与 episode ID 核对 train/validation。SDK 取自既有交付快照，来源仓库 hosea1008/DataInfraSDK，基准提交见 SDK/UPSTREAM_COMMIT。连接配置独立于 Git。数据登记、数据库提交和 OBS 上传由发布者显式执行。
