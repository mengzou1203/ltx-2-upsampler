#!/bin/bash

# ============================================================
# LTX-2 Spatial Upsampler 训练启动脚本
# ============================================================

# 1. 环境配置
export CUDA_VISIBLE_DEVICES=3
source .venv/bin/activate

# 2. 路径配置
CHECKPOINT="/picassox/training-user-data/segmentation/intern_segmentation/zm18/LTX-2/ltx-2-19b-dev.safetensors"
VIDEO_DIR="/picassox/training-user-data/segmentation/intern_segmentation/zm18/openhumanvid/jiangyingdata"
OUTPUT_DIR="upsampler_training_outputs_ltx_2_0313_1e-5"

# 3. 模型配置 (与官方一致)
MID_CHANNELS=1024
NUM_BLOCKS=4
DIMS=3

# 4. 训练参数
LR=1e-5
STEPS=10000
BATCH_SIZE=1
NUM_FRAMES=33
HIGH_RES_H=704
HIGH_RES_W=1280
SCALE=2
DTYPE="bfloat16"

# 5. 日志与保存
SAVE_INTERVAL=1000
LOG_INTERVAL=50

# 6. (可选) 从已有 checkpoint 恢复训练，取消下面的注释
# RESUME_ARGS="--upsampler_ckpt ${OUTPUT_DIR}/upsampler_latest.safetensors \
#              --resume_optimizer ${OUTPUT_DIR}/optimizer_latest.pt"

# 7. (可选) 从官方预训练权重 finetune，取消下面的注释
# OFFICIAL_UPSAMPLER="/picassox/training-user-data/segmentation/intern_segmentation/zm18/LTX-2/ltx-2-spatial-upscaler-x2-1.0.safetensors"
# RESUME_ARGS="--upsampler_ckpt ${OFFICIAL_UPSAMPLER}"
# LR=1e-5

# ============================================================
echo "===================================================="
echo "LTX-2 Spatial Upsampler Training"
echo "===================================================="
echo "  GPU:            ${CUDA_VISIBLE_DEVICES}"
echo "  Video dir:      ${VIDEO_DIR}"
echo "  Output dir:     ${OUTPUT_DIR}"
echo "  Model config:   mid_channels=${MID_CHANNELS}, dims=${DIMS}, blocks=${NUM_BLOCKS}, rational_resampler=True"
echo "  Resolution:     ${HIGH_RES_H}x${HIGH_RES_W} -> $((HIGH_RES_H/SCALE))x$((HIGH_RES_W/SCALE)) (${SCALE}x)"
echo "  Training:       steps=${STEPS}, lr=${LR}, batch=${BATCH_SIZE}, frames=${NUM_FRAMES}"
echo "  Dtype:          ${DTYPE}"
echo "===================================================="

python train_spatial_upsampler.py \
    --video_dir "${VIDEO_DIR}" \
    --checkpoint "${CHECKPOINT}" \
    --output_dir "${OUTPUT_DIR}" \
    --mid_channels ${MID_CHANNELS} \
    --num_blocks_per_stage ${NUM_BLOCKS} \
    --dims ${DIMS} \
    --high_res_h ${HIGH_RES_H} \
    --high_res_w ${HIGH_RES_W} \
    --scale ${SCALE} \
    --num_frames ${NUM_FRAMES} \
    --lr ${LR} \
    --steps ${STEPS} \
    --batch_size ${BATCH_SIZE} \
    --dtype ${DTYPE} \
    --save_interval ${SAVE_INTERVAL} \
    --log_interval ${LOG_INTERVAL} \
    --use_tensorboard \
    --residual_init \
    ${RESUME_ARGS}

if [ $? -eq 0 ]; then
    echo "训练完成! Checkpoint 保存在: ${OUTPUT_DIR}/"
else
    echo "训练出错，请检查日志。"
    exit 1
fi
