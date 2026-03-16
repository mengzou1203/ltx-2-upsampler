# LTX-2 两阶段推理的训练机制分析

## 1. 推理流程回顾

LTX-2 的两阶段推理流程如下：

```
┌─────────────────────────────────────────────────────────────┐
│  Stage 1: 低分辨率生成 (H/2 × W/2)                          │
│  ┌───────────┐    ┌──────────────┐    ┌──────────────────┐  │
│  │ 纯噪声     │ →  │ DiT主模型     │ →  │ 低分辨率 latent   │  │
│  │ (gaussian) │    │ + CFG引导     │    │ + audio latent   │  │
│  └───────────┘    │ 40步去噪      │    └──────────────────┘  │
│                   └──────────────┘                           │
└─────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│  Latent Upsampling: 潜空间上采样                              │
│  ┌──────────────────┐    ┌──────────────┐    ┌───────────┐  │
│  │ 低分辨率 latent    │ →  │ Spatial      │ →  │ 高分辨率   │  │
│  │ (H/2 × W/2)      │    │ Upsampler 2x │    │ latent    │  │
│  └──────────────────┘    └──────────────┘    └───────────┘  │
└─────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│  Stage 2: 高分辨率精修 (H × W)                               │
│  ┌───────────────────┐   ┌──────────────┐   ┌───────────┐  │
│  │ upsampled latent   │ → │ DiT主模型     │ → │ 最终高分辨 │  │
│  │ + 少量噪声         │   │ + Distilled  │   │ 率 latent  │  │
│  │ (noise_scale≈0.6) │   │   LoRA       │   │           │  │
│  └───────────────────┘   │ 4步精修       │   └───────────┘  │
│                          └──────────────┘                   │
└─────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│  VAE Decode                                                 │
│  video latent → Video VAE Decoder → 视频帧 (tiled decoding) │
│  audio latent → Audio VAE Decoder → mel → HiFi-GAN → 音频  │
└─────────────────────────────────────────────────────────────┘
```

> **代码参考**: `packages/ltx-pipelines/src/ltx_pipelines/ti2vid_two_stages.py`

---

## 2. 核心结论：没有"两阶段训练"

**LTX-2 并不存在专门的"两阶段训练"流程。** 两阶段推理是一个**工程组装方案**，由以下独立训练的模块拼接而成：

| 模块 | 训练方式 | 参数量 | 作用 |
|------|---------|--------|------|
| DiT 主模型 | 多分辨率单阶段 flow matching | 19B (14B video + 5B audio) | 在任意分辨率上从噪声生成 latent |
| Spatial Upsampler | 独立训练的潜空间超分模型 | 轻量级 (~数十M) | 将 latent 在潜空间中 2x 上采样 |
| Distilled LoRA | 蒸馏训练（基于已训练好的主模型）| LoRA 适配器 | 让主模型支持少步推理 |
| Video VAE | 独立预训练 | - | 视频像素 ↔ latent 编解码 |
| Audio VAE + Vocoder | 独立预训练 | - | 音频 ↔ latent 编解码 |

---

## 3. 各模块的训练细节

### 3.1 DiT 主模型训练

#### 训练目标

使用 **Flow Matching**（Rectified Flow）框架，模型学习预测 velocity field：

```
训练目标: v_θ(x_t, t) = noise - clean_latent

其中:
  x_t = (1 - σ) * clean_latent + σ * noise    (前向加噪过程)
  σ ∈ [0, 1]                                    (噪声水平/时间步)

损失函数: L = MSE(v_predicted, v_target)
```

#### 多分辨率训练

模型通过 **resolution buckets** 机制在多种分辨率上训练：

```yaml
# 示例配置 (来自 trainer 的 dataset-preparation 文档)
resolution_buckets:
  - "960x544x49"    # 宽×高×帧数
  - "544x960x49"    # 竖屏
  - "512x512x49"    # 方形
  - "768x768x33"    # 更高分辨率，更少帧
```

**关键点**：模型使用 **RoPE (Rotary Position Embeddings)** 作为位置编码：
- Video stream: 3D RoPE (时间 t、高度 y、宽度 x)
- Audio stream: 1D RoPE (仅时间 t)

RoPE 的特性使模型**天然支持任意分辨率的输入**，因为位置编码是相对的、连续的，不受固定分辨率限制。这意味着：
- 训练时在 512×512 上学到的生成能力，可以**泛化**到 640×360 或 1280×720
- 不需要在每个精确分辨率上都训练过

#### 训练数据处理流程

```
原始视频 → 按 resolution bucket 裁剪/缩放 → Video VAE Encode → 预计算 latent
原始音频 → Audio VAE Encode → 预计算 latent
原始文本 → Gemma3 Encode → 预计算 text embedding

训练时直接加载预计算的 latent 和 embedding，避免重复编解码
```

#### 为什么 Stage 1 和 Stage 2 都能工作

| 推理阶段 | 为什么能工作 |
|---------|------------|
| Stage 1 (低分辨率，从纯噪声开始) | 模型见过低分辨率训练数据，标准 flow matching 去噪 |
| Stage 2 (高分辨率，从中间噪声开始) | 模型见过高分辨率训练数据，flow matching 天然支持从任意 σ 开始去噪 |

**Stage 2 从中间噪声水平开始去噪**是 flow matching 的固有能力：

```python
# Stage 2 的起点不是纯噪声，而是：
initial_latent = upsampled_video_latent  # 上采样后的 latent（已有结构信息）
noise_scale = distilled_sigmas[0]        # ≈0.6，不是 1.0

# 实际输入 = (1 - σ) * upsampled_latent + σ * noise
# 模型只需从 σ≈0.6 去噪到 σ=0，相当于"精修"而非"重新生成"
```

### 3.2 Spatial Upsampler 训练

#### 模型架构

```
输入: [B, 128, F, H, W]  (低分辨率 latent)
  │
  ├── Conv2D (128 → 512) + GroupNorm + SiLU
  │
  ├── 4× ResBlock (512 channels)      ← 预上采样特征提取
  │
  ├── Conv2D (512 → 2048) + PixelShuffle(2)  ← 空间 2x 上采样
  │       512 → 2048 channels, 然后 PixelShuffle 重排为 512 × 2H × 2W
  │
  ├── 4× ResBlock (512 channels)      ← 后上采样精修
  │
  └── Conv2D (512 → 128)              ← 输出投影
输出: [B, 128, F, H×2, W×2]  (高分辨率 latent)
```

**注意**：对于视频输入，逐帧处理——将 `(B,C,F,H,W)` reshape 为 `(B*F,C,H,W)` 后应用 2D 卷积。

#### 训练方式（推测，代码中未直接包含训练脚本）

##### 训练数据构造：为什么必须在像素空间下采样后重新编码

构造训练对时，有两种下采样策略：

| 方案 | 做法 | 是否正确 |
|------|------|---------|
| **A: latent 空间直接下采样** | 高分辨率 latent → interpolate → 低分辨率 latent | ❌ 不推荐 |
| **B: 像素空间下采样后重新编码** | 高分辨率视频 → resize → VAE Encode → 低分辨率 latent | ✅ 正确 |

**方案 A 的问题**：VAE 是非线性映射，直接在 latent 空间做 interpolate 下采样，得到的结果**不等于** VAE 在低分辨率下编码的合法表示：

```
Downsample(VAE_Encode(高分辨率视频))  ≠  VAE_Encode(Downsample(高分辨率视频))
```

如果用方案 A 训练，upsampler 学到的输入分布和推理时 Stage 1 实际输出的 latent 分布不匹配，会导致推理质量下降。

**方案 B 是正确做法**：推理时 Stage 1 生成的低分辨率 latent，本质上就是 VAE 在低分辨率下编码空间中的样本。因此训练时的输入也应该来自同一个空间——即对像素空间的低分辨率视频做 VAE 编码。

##### 训练流程

```
同一段视频的两个版本：

高分辨率视频 (1280×720) ──→ VAE Encode ──→ 高分辨率 latent ═══ Ground Truth
       │
  像素空间 resize (bilinear/bicubic)
       ↓
低分辨率视频 (640×360) ───→ VAE Encode ──→ 低分辨率 latent ═══ Input

Loss = MSE( Upsampler(低分辨率 latent), 高分辨率 latent )
```

这样 upsampler 学到的映射是：**从 VAE 低分辨率编码空间 → VAE 高分辨率编码空间**，与推理时的数据分布完全一致。

#### Latent 归一化处理

上采样过程中有一个关键的归一化/反归一化步骤：

```python
def upsample_video(latent, video_encoder, upsampler):
    # 1. 反归一化：恢复到原始 latent 尺度
    latent = video_encoder.per_channel_statistics.un_normalize(latent)
    #    x_original = x_normalized * std + mean

    # 2. 上采样
    latent = upsampler(latent)

    # 3. 重新归一化：保持与后续模块的一致性
    latent = video_encoder.per_channel_statistics.normalize(latent)
    #    x_normalized = (x_original - mean) / std

    return latent
```

`per_channel_statistics` 是在训练集上预计算的每个 latent 通道的均值和标准差，存储在模型 checkpoint 中。

### 3.3 Distilled LoRA 训练

#### 目的

让主模型在**极少步数**（4-8步）下也能生成高质量结果，用于 Stage 2 的快速精修。

#### 训练方式（蒸馏）

```
Teacher: 原始主模型，40步生成的结果作为 ground truth
Student: 主模型 + LoRA adapter，学习在 4-8步内逼近 teacher 的输出

蒸馏 sigmas（预定义的 8 个时间步）:
STAGE_2_DISTILLED_SIGMA_VALUES = [预定义的 sigma 值序列]
```

推理时 Stage 2 使用的就是这些预定义 sigma：
```python
distilled_sigmas = torch.Tensor(STAGE_2_DISTILLED_SIGMA_VALUES).to(device)
```

---

## 4. 为什么不需要"两阶段训练"

### 4.1 Flow Matching 的灵活性

Flow Matching 定义了一个从噪声 (σ=1) 到干净数据 (σ=0) 的连续流。模型学习的是在**任意 σ** 处的 velocity field。这意味着：

```
训练时：模型在 σ ∈ [0, 1] 的所有时间步上学习去噪
推理时：可以从任意 σ 开始去噪

Stage 1: σ 从 1.0 → 0.0 (完整去噪，40步)
Stage 2: σ 从 ~0.6 → 0.0 (部分去噪/精修，4步)
         起点 = 上采样latent + 少量噪声，而非纯噪声
```

### 4.2 RoPE 的分辨率无关性

DiT 使用 RoPE 位置编码而非固定位置编码，因此：

```
训练分辨率: 512×512, 960×544, ...
推理 Stage 1: 640×384 (目标的一半) ← RoPE 自适应
推理 Stage 2: 1280×768 (目标分辨率) ← RoPE 自适应
```

模型不需要在精确的 Stage 1/Stage 2 分辨率上训练过，RoPE 提供了分辨率泛化能力。

### 4.3 类比理解

可以把这个过程类比为**图像编辑**中的"先画草图再精修"：

```
画家（DiT模型）的能力：
  - 能在任意尺寸画布上作画（多分辨率训练）
  - 能从空白画布开始画（从纯噪声去噪）
  - 也能在已有草图上精修细节（从中间噪声去噪）

两阶段推理的组装：
  1. 让画家在小画布上画一幅完整的画（Stage 1）
  2. 用放大镜把小画放大（Spatial Upsampler）
  3. 让画家在放大后的画上补充细节（Stage 2，少量步骤）
```

画家不需要专门学习"先画小图再画大图"这个流程——他天然具备在任意尺寸上作画和精修的能力。

---

## 5. 独立训练 vs 端到端联合训练：优劣对比

LTX-2 采用的是**各模块独立训练**的方案。另一种可能的方案是将 Stage1 + Upsampler + Stage2 作为整体做**端到端联合训练**。两种方案各有优劣。

### 5.1 LTX-2 当前方案：各模块独立训练

```
DiT 主模型 ← 独立训练（多分辨率 flow matching）
Spatial Upsampler ← 独立训练（latent 超分辨率）
Distilled LoRA ← 独立训练（少步蒸馏）
推理时组装为两阶段流水线
```

#### 优势

| 方面 | 说明 |
|------|------|
| **训练成本低** | 19B 的 DiT 只需训练一次，upsampler 只有几十M参数，训练极快。如果联合训练两阶段，需要在一次前向传播中跑两遍 19B 模型，显存和算力需求翻倍 |
| **模块可复用** | 同一个 DiT 模型在 Stage 1 和 Stage 2 中复用；upsampler 可以替换为不同倍率（1.5x / 2x）的版本，无需重新训练主模型 |
| **灵活组合** | 可以自由替换/升级各模块：换更好的 upsampler、换不同的 distilled LoRA、甚至换不同的推理策略（单阶段/两阶段/HQ模式），互不影响 |
| **训练稳定性** | 各模块训练目标明确、损失函数简单（flow matching MSE / latent 超分 MSE / 蒸馏 MSE），不存在多阶段梯度传播的优化难题 |
| **可并行开发** | 不同团队可以并行训练 DiT、upsampler、LoRA，互不阻塞开发进度 |
| **调试简单** | 某一阶段效果不好时，可以独立排查，不需要在整个 pipeline 中定位问题 |

#### 劣势

| 方面 | 说明 |
|------|------|
| **误差累积** | 各模块独立优化自己的目标，没有全局一致性约束。Stage 1 的生成误差 → upsampler 放大误差 → Stage 2 可能无法完全修复。每个模块都是"局部最优"，不是"全局最优" |
| **分布不匹配 (distribution gap)** | Upsampler 训练时见到的是 VAE 编码的**真实视频** latent，但推理时收到的是 DiT **生成的** latent。生成 latent 和真实 latent 之间存在分布差异（生成的可能有瑕疵/噪声残留），upsampler 可能无法完美处理这种 out-of-distribution 输入 |
| **Stage 2 起点次优** | Stage 2 从 upsampled latent + 噪声开始去噪，但这个起点的质量完全取决于 upsampler。如果 upsampler 引入了结构性的偏差（如模糊/伪影），Stage 2 的少步精修可能无法修复 |
| **模块间信息丢失** | Stage 1 生成的丰富中间信息（注意力图、中间特征）没有传递给 Stage 2，Stage 2 必须从上采样后的 latent 重新理解整个场景 |

### 5.2 替代方案：端到端联合训练

```
Stage 1 DiT → Upsampler → Stage 2 DiT
              ↑ 梯度端到端回传 ↑
           全局 Loss 联合优化
```

#### 优势

| 方面 | 说明 |
|------|------|
| **全局最优** | 端到端优化使得 Stage 1 的生成、upsampler 的上采样、Stage 2 的精修三者协同优化，达到全局最优而非各自局部最优 |
| **自动适应分布** | Upsampler 在训练过程中自然适应 Stage 1 DiT 生成的 latent 分布（而非真实视频的 latent 分布），消除 distribution gap |
| **Stage 1 可以"偷懒"** | 如果 Stage 2 能补救，Stage 1 可以学习把计算资源集中在全局结构和语义上，而将高频细节留给 Stage 2，形成自然的分工 |
| **信息传递** | 可以设计 skip connection 或 feature sharing 机制，让 Stage 1 的中间特征直接传递给 Stage 2，减少信息损失 |

#### 劣势

| 方面 | 说明 |
|------|------|
| **训练成本极高** | 一次前向传播需要跑两遍 19B DiT + upsampler，显存需求约为独立训练的 3-4 倍；反向传播需要存储整个计算图的中间激活，进一步增加显存。对于 19B 参数量的模型，这几乎不可行 |
| **梯度传播困难** | 梯度需要从 Stage 2 通过 upsampler 回传到 Stage 1，路径极长（两次完整的 DiT 去噪循环 + upsampler），容易出现梯度消失/爆炸，训练极不稳定 |
| **丧失灵活性** | Stage 1 和 Stage 2 变成了耦合系统，无法单独替换 upsampler（比如从 2x 换成 1.5x）、无法切换单阶段推理，更换任何一个模块都需要重新联合训练 |
| **工程复杂度高** | 需要处理两阶段的噪声调度协调、内存管理、梯度裁剪等大量工程问题；分布式训练的复杂度也会大幅增加 |
| **收益不确定** | 以 LTX-2 目前的效果来看，独立训练 + Stage 2 精修已经足够好。联合训练带来的边际收益可能不值得数倍的训练成本 |

### 5.3 对比总结

```
                    独立训练 (LTX-2 方案)          端到端联合训练
                    ─────────────────────        ─────────────────
训练成本              ✅ 低                        ❌ 极高 (3-4x)
训练稳定性            ✅ 稳定                      ❌ 困难 (长梯度链)
模块灵活性            ✅ 高 (可自由替换)            ❌ 低 (耦合)
工程复杂度            ✅ 低                        ❌ 高
全局最优性            ❌ 局部最优拼接               ✅ 全局最优
分布一致性            ❌ 存在 gap                  ✅ 自然对齐
模块间协同            ❌ 无                        ✅ 可协同分工
```

### 5.4 LTX-2 选择独立训练的合理性

对于 **19B 参数量**的模型，端到端联合训练在当前硬件条件下几乎不可行——这是最现实的约束。

同时，LTX-2 通过以下设计**缓解了独立训练的劣势**：

1. **Stage 2 精修弥补分布差异** — 即使 upsampler 对生成 latent 的处理不完美，Stage 2 的 DiT 精修可以作为"纠错器"，从加噪后的上采样 latent 重新去噪，修复 upsampler 引入的偏差
2. **Distilled LoRA 适配 Stage 2 场景** — 蒸馏 LoRA 专门为少步推理优化，一定程度上适应了从中间噪声水平去噪的任务特性
3. **Flow Matching 的鲁棒性** — Flow matching 模型对输入的小扰动有较强的鲁棒性，即使 upsampled latent 不完美，模型也能将其引导到合理的输出

本质上，LTX-2 的设计哲学是：**用工程的灵活性换取训练的可行性，再用 Stage 2 精修来弥补全局非最优的损失**。

---

## 6. 总结

```
┌───────────────────────────────────────────────────────────────────┐
│                    LTX-2 训练 vs 推理 对比                        │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  训练（各模块独立）                                                │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐           │
│  │ DiT 主模型    │  │  Spatial     │  │  Distilled   │           │
│  │ 多分辨率      │  │  Upsampler   │  │  LoRA        │           │
│  │ Flow Matching │  │  Latent 超分  │  │  少步蒸馏    │           │
│  └──────────────┘  └──────────────┘  └──────────────┘           │
│         │                 │                 │                    │
│         └─────────────────┼─────────────────┘                    │
│                           │                                      │
│                    ┌──────▼──────┐                                │
│                    │  工程组装    │                                │
│                    └──────┬──────┘                                │
│                           │                                      │
│  推理（两阶段流水线）       ▼                                      │
│  ┌──────────────────────────────────────────────────────┐        │
│  │ Stage1: DiT(低分辨率) → Upsampler → Stage2: DiT+LoRA │        │
│  └──────────────────────────────────────────────────────┘        │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

**要点**：
1. 主模型 DiT 只做单阶段 flow matching 训练，靠多分辨率数据 + RoPE 实现分辨率泛化
2. Spatial Upsampler 是独立训练的轻量级潜空间超分模型
3. Distilled LoRA 是独立蒸馏训练的少步推理适配器
4. 两阶段推理利用了 flow matching 天然支持"从任意噪声水平开始去噪"的能力
5. Stage 2 本质上是一个 **img2img 式的精修过程**，以上采样后的 latent 为起点
