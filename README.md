# LTX-2 Spatial Upsampler 训练与测试

基于 [LTX-2](https://github.com/Lightricks/LTX-2) 的 Spatial Upsampler 模块，训练一个轻量级卷积网络在 VAE latent space 中进行 **2x 空间上采样**。

## 在 LTX-2 两阶段推理中的位置

```
Stage 1: DiT 低分辨率生成 (H/2 x W/2, 40步去噪)
                    │
                    ▼
         Spatial Upsampler 2x  ← 本项目训练的模块
                    │
                    ▼
Stage 2: DiT 高分辨率精修 (H x W, 4步去噪 + Distilled LoRA)
                    │
                    ▼
            VAE Decode → 最终视频
```

Spatial Upsampler 是独立训练的轻量级模块（~498M 参数），将低分辨率 latent `[B, 128, F, H, W]` 上采样为 `[B, 128, F, 2H, 2W]`。

## 项目结构

```
.
├── README.md                          # 本文件
├── docs/
│   ├── LTX2_two_stage_training_analysis.md   # 两阶段推理的训练机制分析
│   ├── train_spatial_upsampler_README.md      # 训练详细文档
│   └── test_spatial_upsampler_README.md       # 测试详细文档
│
├── train_spatial_upsampler.py         # 训练脚本
├── train_spatial_upsampler.sh         # 训练启动脚本
├── test_spatial_upsampler.py          # 单模型测试脚本
├── batch_test_compare.sh              # 多模型批量对比测试
├── test_ori_guanfang.sh               # 官方原始模型测试
│
├── inference.py                       # LTX-2 完整两阶段推理（参考）
├── inference.sh                       # 推理启动脚本
│
├── packages/                          # LTX-2 源码（ltx-core, ltx-pipelines, ltx-trainer）
│   ├── ltx-core/                      # 核心模型，含 Upsampler 架构定义
│   ├── ltx-pipelines/                 # 推理 pipeline
│   └── ltx-trainer/                   # 官方训练工具
│
└── txt/                               # 测试视频对应的 prompt
```

## 模型架构

```
输入: [B, 128, F, H, W]  (un-normalized latent)
  │
  ├── Conv3D (128 → 1024) + GroupNorm + SiLU
  ├── 4x ResBlock (1024 channels, 3D Conv)
  ├── SpatialRationalResampler (1024ch, 2x)    ← Conv2D + PixelShuffle(2) + BlurDownsample
  ├── 4x ResBlock (1024 channels, 3D Conv)
  └── Conv3D (1024 → 128)

输出: [B, 128, F, 2H, 2W]
```

关键设计：
- **3D 卷积**（dims=3）：利用时间维度信息，帧间一致性更好
- **SpatialRationalResampler**：PixelShuffle 上采样 + 抗锯齿 BlurDownsample，比直接 PixelShuffle 更平滑
- **可选 residual_init**：零初始化 final_conv，初始输出 = bilinear baseline + 学习到的残差

## 训练原理

```
同一段视频:
  高分辨率 (704x1280) → VAE Encode → high_latent (GT)
  像素空间 resize ↓
  低分辨率 (352x640)  → VAE Encode → low_latent (输入)

Loss = MSE( Upsampler(un_normalize(low_latent)), un_normalize(high_latent) )
```

**必须在像素空间下采样后重新 VAE Encode**（而非 latent 空间 interpolate），因为 VAE 是非线性映射，直接在 latent 空间下采样的分布与推理时 Stage 1 输出的分布不匹配。详见 `docs/LTX2_two_stage_training_analysis.md`。

## 环境准备

```bash
# 方式 1: 使用 uv（推荐）
uv sync --frozen
source .venv/bin/activate

# 方式 2: pip
pip install torch av safetensors einops numpy tensorboard
```

### 依赖模型

| 文件 | 用途 | 来源 |
|------|------|------|
| `ltx-2-19b-dev.safetensors` | VAE Encoder/Decoder | [HuggingFace LTX-2](https://huggingface.co/Lightricks/LTX-2) |
| `ltx-2-spatial-upscaler-x2-1.0.safetensors` | 官方预训练 Upsampler（可选，用于 finetune 或对比） | 同上 |

## 快速开始

### 训练

```bash
# 从官方权重 finetune（推荐）
python train_spatial_upsampler.py \
    --video_dir /path/to/training_videos \
    --checkpoint /path/to/ltx-2-19b-dev.safetensors \
    --upsampler_ckpt /path/to/ltx-2-spatial-upscaler-x2-1.0.safetensors \
    --output_dir upsampler_finetune_outputs \
    --lr 1e-5 \
    --steps 10000 \
    --batch_size 1 \
    --num_frames 33 \
    --high_res_h 704 \
    --high_res_w 1280 \
    --dims 3 \
    --use_tensorboard

# 从零训练
python train_spatial_upsampler.py \
    --video_dir /path/to/training_videos \
    --checkpoint /path/to/ltx-2-19b-dev.safetensors \
    --output_dir upsampler_training_outputs \
    --lr 1e-4 \
    --steps 10000
```

详细参数说明见 `docs/train_spatial_upsampler_README.md`。

### 测试

```bash
# 单个视频测试
python test_spatial_upsampler.py \
    --input_video /path/to/test_video.mp4 \
    --checkpoint /path/to/ltx-2-19b-dev.safetensors \
    --upsampler_path /path/to/upsampler_step_010000.safetensors \
    --output_dir test_outputs
```

测试输出 6 个对比视频 + 定量指标（PSNR、latent MSE、Cosine Similarity）：

| 输出文件 | 说明 |
|---------|------|
| `1_input_low_res.mp4` | 低分辨率输入 |
| `1_input_high_res_gt.mp4` | 高分辨率 Ground Truth |
| `2_low_res_decoded.mp4` | 低分辨率 VAE 重建 |
| `3_upsampled_decoded.mp4` | **Upsampler 上采样结果** |
| `4_high_res_gt_reconstructed.mp4` | 高分辨率 VAE 重建（质量上限） |
| `5_naive_bilinear_decoded.mp4` | Bilinear 插值 baseline |

### 批量对比测试

```bash
# 多模型对比（编辑脚本中的模型路径后运行）
bash batch_test_compare.sh
```

输出结构按 `模型名/输出类型/scene_X.mp4` 组织，便于横向对比。

## 训练建议

| 场景 | 学习率 | 步数 | 说明 |
|------|--------|------|------|
| 从官方权重 finetune | 1e-5 | 5k~10k | 推荐，收敛快，效果稳定 |
| 从零训练 | 1e-4 | 10k~20k | 需要更多步数和数据 |
| 从零训练 + residual_init | 1e-4 | 10k~20k | 初始输出 = bilinear，渐进学习残差 |

- 显存需求：~6-10 GB（batch_size=1），仅加载 VAE Encoder + Upsampler，不需要 19B DiT
- 训练数据：建议几百到上千个多样化视频
- 定期用 `test_spatial_upsampler.py` 检查视觉效果

## 相关文档

- [训练详细指南](docs/train_spatial_upsampler_README.md) - 完整参数说明、显存估算、恢复训练
- [测试详细指南](docs/test_spatial_upsampler_README.md) - 测试原理、指标解读、输出文件说明
- [两阶段推理训练机制分析](docs/LTX2_two_stage_training_analysis.md) - 为什么采用独立训练而非端到端训练
