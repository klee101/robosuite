#!/bin/bash

# 定义参数
WIDTH=1024
HEIGHT=1024
STEPS=500
COLD_START=20

# 定义要测试的环境数量列表
ENVS=(1 8 16 32 64)

# 循环执行
for NUM in "${ENVS[@]}"
do
    echo "--------------------------------------------------------"
    echo "Running benchmark for ENVS: $NUM | RES: ${WIDTH}x${HEIGHT}"
    echo "--------------------------------------------------------"
    
    # 执行 Python 脚本
    # 注意：确保 benchmark.py 中使用了之前建议的动态路径逻辑
    python benchmark.py \
        --num_envs "$NUM" \
        --width "$WIDTH" \
        --height "$HEIGHT" \
        --steps "$STEPS" \
        --cold_start "$COLD_START" \
        --plot

done

echo "All benchmarks completed."