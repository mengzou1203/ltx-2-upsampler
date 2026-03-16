# LTX-2 Spatial Upsampler 训练指南

## 概述

训练一个轻量级卷积网络 (`LatentUpsampler`)，在 VAE latent space 中进行 **2x 空间上采样**。

**核心思路：**
- 输入：低分辨率视频 → VAE Encode → 低分辨率 latent
- 目标：高分辨率视频 → VAE Encode → 高分辨率 latent
- 损失函数：un-normalized latent space 上的 MSE

```
低分辨率视频 (352x640) → VAE Encoder → low_latent → Upsampler → pred_latent
高分辨率视频 (704x1280) → VAE Encoder → high_latent (GT)
Loss = MSE(pred_latent, high_latent)
```

## 环境准备

```bash
cd /picassox/intelligent-l20x-cpfs/segmentation/intern_segmentation/zm18/LTX-2

# 确保依赖已安装
pip install av safetensors einops torch numpy
# 可选
pip install tensorboard
```

## 数据准备

准备一个目录，包含训练用的视频文件（支持 `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`, `.flv`）。

- 视频分辨率不限，脚本会自动 resize
- 每个视频至少需要 `num_frames` 帧（默认 9 帧）
- 建议准备 **几百到上千个** 视频以获得足够的多样性

## 快速开始

### 从零训练

```bash
python train_spatial_upsampler.py \
    --video_dir /path/to/training_videos \
    --checkpoint /picassox/intelligent-l20x-cpfs/segmentation/intern_segmentation/LTX-2.3/ltx-2.3-22b-dev.safetensors \
    --output_dir upsampler_training_outputs \
    --steps 10000
```

### 从 checkpoint 恢复训练

```bash
python train_spatial_upsampler.py \
    --video_dir /path/to/training_videos \
    --checkpoint /picassox/intelligent-l20x-cpfs/segmentation/intern_segmentation/LTX-2.3/ltx-2.3-22b-dev.safetensors \
    --upsampler_ckpt upsampler_training_outputs/upsampler_latest.safetensors \
    --resume_optimizer upsampler_training_outputs/optimizer_latest.pt \
    --output_dir upsampler_training_outputs \
    --steps 20000
```

### 从官方预训练权重 finetune

```bash
python train_spatial_upsampler.py \
    --video_dir /path/to/training_videos \
    --checkpoint /picassox/intelligent-l20x-cpfs/segmentation/intern_segmentation/LTX-2.3/ltx-2.3-22b-dev.safetensors \
    --upsampler_ckpt /picassox/intelligent-l20x-cpfs/segmentation/intern_segmentation/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.0.safetensors \
    --output_dir upsampler_finetune_outputs \
    --lr 1e-5 \
    --steps 5000
```

## 参数说明

### 必需参数

| 参数 | 说明 |
|------|------|
| `--video_dir` | 训练视频目录（会递归扫描子目录） |
| `--checkpoint` | LTX-2 主模型 safetensors 文件（用于加载 VAE Encoder） |

### 模型参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--upsampler_ckpt` | None | 已有的 upsampler checkpoint（用于恢复/finetune） |
| `--resume_optimizer` | None | optimizer 状态文件（用于精确恢复训练） |
| `--mid_channels` | 512 | Upsampler 中间层通道数 |
| `--num_blocks_per_stage` | 4 | 每个 stage 的 ResBlock 数量 |
| `--dims` | 2 | 卷积维度（2=2D卷积，3=3D卷积） |

### 分辨率参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--high_res_h` | 704 | 高分辨率高度（必须能被 32 整除） |
| `--high_res_w` | 1280 | 高分辨率宽度（必须能被 32 整除） |
| `--scale` | 2 | 上采样倍数 |
| `--num_frames` | 9 | 每个 clip 的帧数（必须满足 1+8k，如 1, 9, 17, 25...） |

> 低分辨率 = 高分辨率 / scale，也必须能被 32 整除。默认 704/2=352, 1280/2=640，均满足。

### 训练参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--lr` | 1e-4 | 学习率 |
| `--weight_decay` | 0.01 | 权重衰减 |
| `--steps` | 10000 | 总训练步数 |
| `--batch_size` | 1 | 批大小（显存受限建议保持 1） |
| `--grad_clip` | 1.0 | 梯度裁剪范数（0 表示不裁剪） |
| `--lr_warmup_steps` | 0 | 学习率 warmup 步数 |
| `--num_workers` | 4 | DataLoader worker 数 |
| `--dtype` | bfloat16 | 训练精度 |

### 输出参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--output_dir` | upsampler_training_outputs | 输出目录 |
| `--save_interval` | 1000 | 每 N 步保存 checkpoint |
| `--log_interval` | 50 | 每 N 步打印日志 |
| `--use_tensorboard` | False | 启用 TensorBoard 日志 |

## 输出文件

训练过程会在 `output_dir` 下生成：

```
upsampler_training_outputs/
├── upsampler_step_001000.safetensors   # 模型权重 (step 1000)
├── optimizer_step_001000.pt            # optimizer 状态
├── upsampler_step_002000.safetensors
├── optimizer_step_002000.pt
├── ...
├── upsampler_latest.safetensors        # → 指向最新模型的符号链接
├── optimizer_latest.pt                 # → 指向最新 optimizer 的符号链接
└── tb_logs/                            # TensorBoard 日志 (如果启用)
```

## 测试已训练的模型

使用 `test_spatial_upsampler.py` 评估训练效果：

```bash
python test_spatial_upsampler.py \
    --input_video output.mp4 \
    --checkpoint /picassox/intelligent-l20x-cpfs/segmentation/intern_segmentation/LTX-2.3/ltx-2.3-22b-dev.safetensors \
    --upsampler_path upsampler_training_outputs/upsampler_latest.safetensors \
    --output_dir upsampler_test_outputs
```

测试脚本会生成对比视频并输出 PSNR 等指标，详见 `test_spatial_upsampler_README.md`。

## 显存估算

| 组件 | 估算显存 |
|------|----------|
| VAE Encoder (frozen) | ~2-3 GB |
| Upsampler (trainable) | ~0.5-1 GB |
| 低/高分辨率视频 + latent | ~2-4 GB |
| 梯度 + optimizer 状态 | ~1-2 GB |
| **总计 (batch_size=1)** | **~6-10 GB** |

建议使用 **至少 16GB 显存** 的 GPU。如果显存不足，可以：
- 减小 `num_frames`（如 9 → 1，但效果可能下降）
- 减小分辨率（如 `--high_res_h 512 --high_res_w 512 --scale 2`）
- 使用 `float16` 代替 `bfloat16`

## 训练建议

1. **学习率**：从零训练建议 `1e-4`，finetune 建议 `1e-5` 到 `5e-5`
2. **训练步数**：通常 5000-20000 步可以看到明显效果
3. **观察 loss**：loss 应该在前几百步快速下降，然后逐渐收敛
4. **定期测试**：建议每隔几千步用 `test_spatial_upsampler.py` 检查视觉效果
5. **数据多样性**：训练视频越多样（场景、运动、内容），泛化效果越好
