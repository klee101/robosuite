#!/bin/bash

# --- 配置参数 ---
WIDTH=1024
HEIGHT=1024
STEPS=50         # nsys 开启时性能损耗较大，建议步数稍作缩减
COLD_START=10
NSYS_PATH="/opt/nvidia/nsight-systems/2025.5.2/bin/nsys"

# 定义要测试的环境数量列表
ENVS=(1 8 16 32 64)

for NUM in "${ENVS[@]}"
do
    REPORT_DIR="results_env${NUM}_${WIDTH}x${HEIGHT}"
    mkdir -p "$REPORT_DIR"
    
    # 定义输出路径（nsys 会自动补全 .nsys-rep）
    OUTPUT_PATH="${REPORT_DIR}/nsys_env${NUM}_profile"

    echo "[Process] Running profiling for $NUM envs..."

    $NSYS_PATH profile \
        --trace=osrt,cuda,nvtx,vulkan,opengl \
        --gpu-metrics-devices=all \
        --gpuctxsw=true \
        --force-overwrite=true \
        --output="$OUTPUT_PATH" \
        python benchmark.py --num_envs "$NUM" --width "$WIDTH" --height "$HEIGHT" --steps "$STEPS"

    echo "[Done] Report generated: ${OUTPUT_PATH}.nsys-rep"
done

echo "All Nsys profiling tasks completed."