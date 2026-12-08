# 29 和 211

新任务使用大盘固定检出 `/mnt/sfs/public/code/embodied-data-pipeline-v0.1.3`，用 `git describe --tags --exact-match` 核对版本。历史任务按各自启动记录定位检出。29 使用 /mnt/sfs_turbo/public/apps/miniforge3/envs/cosmos-framework-py312/bin/python。211 使用 /mnt/data/zhangqinchuan/envs/embodied-data-pipeline-v1/bin/python，该环境复用原 env-x86 的解码和 Arrow 库，另外提供写词表所需的 pandas。不要混用 x86_64 与 aarch64 的解释器。

生产数据在原来挂载上。共享代码版本可用 git rev-parse HEAD 与 GitHub 对照。凭据留在个人机器；服务器的共享检出不保存个人 GitHub token。需要更新时，从个人账号拉取标签并推送到共享 bare 镜像，之后在新的版本检出中启动任务。
