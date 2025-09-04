#!/bin/bash

# 设置源路径和目标路径
SOURCE_PATH="/ssd7/haozeng/sglang/"
REMOTE_USER="ubuntu"
REMOTE_HOST="14.103.158.32"
REMOTE_PATH="/ssd_1234/haozeng/workspace/sglang/"

# 运行 rsync 命令
rsync -av --exclude 'out' --exclude 'wandb' "$SOURCE_PATH" "$REMOTE_USER@$REMOTE_HOST:$REMOTE_PATH"

# 检查 rsync 命令的执行状态
if [ $? -eq 0 ]; then
  echo "文件同步成功"
else
  echo "文件同步失败"
fi
