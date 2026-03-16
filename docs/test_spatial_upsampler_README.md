# LTX-2 Spatial Upsampler 独立测试工具

## 背景

LTX-2 的两阶段推理中，**Spatial Upsampler** 是连接 Stage 1（低分辨率生成）和 Stage 2（高分辨率精修）的桥梁。它是一个独立训练的轻量级卷积网络（~数十M 参数），负责将 VAE latent 在潜空间中做 2x 空间上采样。

```
Stage 1 输出              Spatial Upsampler            Stage 2 输入
[B, 128, F, H, W]  ──→  latent 空间 2x 上采样  ──→  [B, 128, F, 2H, 2W]
```

本脚本将 Upsampler **从完整 pipeline 中剥离出来**，单独加载并用真实视频进行端到端测试，量化评估其上采样质量。

---

## 测试原理

核心思路：用同一段视频的低分辨率和高分辨率版本，构造 "输入-GT" 配对，评估 Upsampler 的还原能力。

```
原始视频
  │
  ├── resize 到低分辨率 (e.g. 352×640)
  │     └── VAE Encode ──→ 低分辨率 latent ─┬── Spatial Upsampler ──→ 上采样 latent ──→ VAE Decode ──→ ★ 上采样视频
  │                                          ├── Naive Bilinear 2x  ──→ baseline latent ──→ VAE Decode ──→ baseline 视频
  │                                          └── 直接 VAE Decode ──→ 低分辨率重建视频
  │
  └── resize 到高分辨率 (e.g. 704×1280)
        └── VAE Encode ──→ GT latent ──→ VAE Decode ──→ GT 重建视频
                              │
                        与上采样 latent 对比
                        (MSE / Cosine Similarity)
```

**为什么要在像素空间 resize 后再 VAE Encode（而不是直接在 latent 空间 interpolate）？**

因为 VAE 是非线性映射：`Downsample(Encode(x)) ≠ Encode(Downsample(x))`。Upsampler 训练时的输入就是对低分辨率视频做 VAE 编码得到的 latent，推理时 Stage 1 的输出也属于这个分布。所以测试时也必须遵循同样的数据构造方式，否则会引入分布不匹配。

---

## 加载的模型

| 模型 | 来源 | 用途 |
|------|------|------|
| **Spatial Upsampler** | `ltx-2.3-spatial-upscaler-x2-1.0.safetensors` | 被测模块，latent 2x 上采样 |
| **VAE Encoder** | `ltx-2.3-22b-dev.safetensors` (vae.encoder.*) | 视频 → latent 编码 + per_channel_statistics 归一化 |
| **VAE Decoder** | `ltx-2.3-22b-dev.safetensors` (vae.decoder.*) | latent → 视频解码，用于可视化 |

> 注意：**不加载 DiT 主模型**（19B 参数），因此显存需求远小于完整 pipeline。

---

## 输出文件说明

脚本会在 `--output_dir`（默认 `upsampler_test_outputs/`）下生成 6 个视频：

| 文件名 | 分辨率 | 说明 |
|--------|--------|------|
| `1_input_low_res.mp4` | 352×640 | 低分辨率输入视频（像素空间 resize） |
| `1_input_high_res_gt.mp4` | 704×1280 | 高分辨率原始视频（Ground Truth） |
| `2_low_res_decoded.mp4` | 低分辨率 | 低分辨率 latent 直接 VAE Decode（看 VAE 编解码损失） |
| `3_upsampled_decoded.mp4` | 704×1280 | **Upsampler 上采样后 VAE Decode（核心结果）** |
| `4_high_res_gt_reconstructed.mp4` | 704×1280 | 高分辨率 GT 经 VAE Encode→Decode 的重建（质量上限） |
| `5_naive_bilinear_decoded.mp4` | 704×1280 | latent 空间 bilinear 上采样后 VAE Decode（baseline） |

**对比关系**：

- `3` vs `4`：Upsampler 上采样 vs VAE 重建上限 → 看 Upsampler 还原高频细节的能力
- `3` vs `5`：Upsampler vs naive bilinear → 看学习到的上采样比简单插值好多少
- `4` vs `1_high_res_gt`：VAE 自身的编解码损失

---

## 定量指标

脚本会输出两组指标：

### Latent 空间

| 指标 | 对比对 | 含义 |
|------|--------|------|
| MSE | upsampled vs GT latent | latent 距离，越小越好 |
| Cosine Similarity | upsampled vs GT latent | 方向一致性，越接近 1 越好 |
| MSE 降低比例 | upsampler vs naive bilinear | Upsampler 相对简单插值的提升幅度 |

### 像素空间

| 指标 | 对比对 | 含义 |
|------|--------|------|
| PSNR | upsampled decoded vs original | 上采样结果的重建质量 |
| PSNR | naive bilinear decoded vs original | baseline 重建质量 |
| PSNR | VAE GT reconstructed vs original | VAE 重建的质量天花板 |

---

## 使用方法

```bash
cd /picassox/intelligent-l20x-cpfs/segmentation/intern_segmentation/zm18/LTX-2

# 使用默认参数（output.mp4 作为测试视频，352×640 低分辨率）
python test_spatial_upsampler.py

# 自定义输入和分辨率
python test_spatial_upsampler.py \
  --input_video images/result_home.mp4 \
  --low_res_h 352 \
  --low_res_w 640 \
  --max_frames 33 \
  --fps 24 \
  --output_dir upsampler_test_outputs

# 使用 float32 精度（更准确但更慢）
python test_spatial_upsampler.py --dtype float32
```

### 参数一览

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--input_video` | `output.mp4` | 输入视频路径 |
| `--checkpoint` | `ltx-2.3-22b-dev.safetensors` | 主模型 checkpoint（含 VAE） |
| `--upsampler_path` | `ltx-2.3-spatial-upscaler-x2-1.0.safetensors` | Upsampler 权重 |
| `--output_dir` | `upsampler_test_outputs` | 输出目录 |
| `--low_res_h` | 352 | 低分辨率高度（高分辨率 = 2x） |
| `--low_res_w` | 640 | 低分辨率宽度（高分辨率 = 2x） |
| `--max_frames` | 33 | 最大帧数（自动裁剪到 1+8k） |
| `--fps` | 24.0 | 输出视频帧率 |
| `--dtype` | bfloat16 | 推理精度 |

---

## 注意事项

1. **帧数要求**：VAE Encoder 要求输入帧数满足 `1 + 8k`（如 1, 9, 17, 25, 33），脚本会自动裁剪
2. **显存占用**：仅加载 VAE + Upsampler，不加载 19B DiT；模型按需加载、用完即释放，峰值显存主要取决于 VAE Decoder 和视频分辨率
3. **归一化**：Upsampler 前后有 `per_channel_statistics` 的反归一化/归一化操作（存储在 VAE checkpoint 中），脚本通过 `upsample_video()` 函数自动处理
4. **分辨率选择**：`low_res_h` 和 `low_res_w` 应选择能被 32 整除的值（VAE 的空间压缩比为 32x）
