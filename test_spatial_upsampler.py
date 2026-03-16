"""
Spatial Upsampler 独立测试脚本 (模式B: 真实视频)

测试流程:
  1. 读取视频 → resize 到低分辨率 → VAE Encode → 低分辨率 latent
  2. Spatial Upsampler 上采样 → 高分辨率 latent
  3. VAE Decode 低分辨率 latent → 低分辨率视频 (baseline)
  4. VAE Decode 高分辨率 latent → 上采样后视频
  5. 保存对比结果

用法:
  python test_spatial_upsampler.py --input_video <video_path> [options]
"""

import argparse
import logging
import os
import sys
import time

import av
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange

# 添加包路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "packages/ltx-core/src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "packages/ltx-pipelines/src"))

from ltx_core.loader.single_gpu_model_builder import SingleGPUModelBuilder
from ltx_core.loader.sd_ops import SDOps
from ltx_core.model.upsampler.model import LatentUpsampler, upsample_video
from ltx_core.model.upsampler.model_configurator import LatentUpsamplerConfigurator
from ltx_core.model.video_vae.model_configurator import (
    VAE_DECODER_COMFY_KEYS_FILTER,
    VAE_ENCODER_COMFY_KEYS_FILTER,
    VideoDecoderConfigurator,
    VideoEncoderConfigurator,
)
from ltx_core.model.video_vae.video_vae import VideoDecoder, VideoEncoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ─────────────────── 默认路径 ───────────────────
DEFAULT_CHECKPOINT = "/picassox/training-user-data/segmentation/intern_segmentation/zm18/LTX-2/ltx-2-19b-dev.safetensors"
DEFAULT_UPSAMPLER = "/picassox/intelligent-l20x-cpfs/segmentation/intern_segmentation/zm18/LTX-2/upsampler_training_outputs_ltx_2_0313_from_guanfang/upsampler_step_010000.safetensors"
DEFAULT_INPUT_VIDEO = os.path.join("/picassox/intelligent-l20x-cpfs/segmentation/intern_segmentation/zm18/LTX-2/outputs/scene_5.mp4")


# ─────────────────── 视频读取 ───────────────────
def read_video_frames(path: str, max_frames: int, target_h: int, target_w: int) -> torch.Tensor:
    """读取视频并 resize 到目标分辨率, 返回 [1, 3, F, H, W] in [-1, 1]"""
    container = av.open(path)
    video_stream = next(s for s in container.streams if s.type == "video")

    frames = []
    for frame in container.decode(video_stream):
        rgb = frame.to_rgb().to_ndarray()  # (H, W, 3) uint8
        frames.append(torch.from_numpy(rgb).float())
        if len(frames) >= max_frames:
            break
    container.close()

    # 裁剪帧数到 1 + 8*k
    n = len(frames)
    valid_n = 1 + ((n - 1) // 8) * 8
    frames = frames[:valid_n]
    logger.info(f"读取 {n} 帧, 裁剪到 {valid_n} 帧 (满足 1+8k)")

    # (F, H, W, 3) -> (1, 3, F, H, W)
    video = torch.stack(frames, dim=0)  # (F, H, W, 3)
    video = rearrange(video, "f h w c -> 1 c f h w")

    # resize 到目标分辨率
    _, c, f, h_orig, w_orig = video.shape
    if h_orig != target_h or w_orig != target_w:
        # 逐帧 resize
        video_2d = rearrange(video, "b c f h w -> (b f) c h w")
        video_2d = F.interpolate(video_2d, size=(target_h, target_w), mode="bilinear", align_corners=False)
        video = rearrange(video_2d, "(b f) c h w -> b c f h w", b=1, f=f)
        logger.info(f"Resize: {h_orig}x{w_orig} -> {target_h}x{target_w}")

    # 归一化到 [-1, 1]
    video = video / 127.5 - 1.0
    return video


# ─────────────────── 视频保存 ───────────────────
def save_video(frames_tensor: torch.Tensor, output_path: str, fps: float = 24.0):
    """保存 [1, 3, F, H, W] ([-1,1]) 的 tensor 为 mp4"""
    # -> [F, H, W, 3] uint8
    frames = (((frames_tensor[0] + 1.0) / 2.0).clamp(0.0, 1.0) * 255.0).to(torch.uint8)
    frames = rearrange(frames, "c f h w -> f h w c").cpu().numpy()

    container = av.open(output_path, mode="w")
    stream = container.add_stream("libx264", rate=int(fps))
    stream.width = frames.shape[2]
    stream.height = frames.shape[1]
    stream.pix_fmt = "yuv420p"

    for frame_array in frames:
        frame = av.VideoFrame.from_ndarray(frame_array, format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)

    for packet in stream.encode():
        container.mux(packet)
    container.close()
    logger.info(f"视频已保存: {output_path} ({frames.shape[0]} 帧, {frames.shape[1]}x{frames.shape[2]})")


# ─────────────────── 模型加载 ───────────────────
def load_upsampler(path: str, device: torch.device, dtype: torch.dtype) -> LatentUpsampler:
    logger.info(f"加载 Spatial Upsampler: {path}")
    builder = SingleGPUModelBuilder(
        model_class_configurator=LatentUpsamplerConfigurator,
        model_path=path,
    )
    model = builder.build(device=device, dtype=dtype)
    model.eval()
    logger.info(f"Upsampler 参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    return model


def load_vae_encoder(checkpoint_path: str, device: torch.device, dtype: torch.dtype) -> VideoEncoder:
    logger.info(f"加载 VAE Encoder from: {checkpoint_path}")
    builder = SingleGPUModelBuilder(
        model_class_configurator=VideoEncoderConfigurator,
        model_path=checkpoint_path,
        model_sd_ops=VAE_ENCODER_COMFY_KEYS_FILTER,
    )
    model = builder.build(device=device, dtype=dtype)
    model.eval()
    return model


def load_vae_decoder(checkpoint_path: str, device: torch.device, dtype: torch.dtype) -> VideoDecoder:
    logger.info(f"加载 VAE Decoder from: {checkpoint_path}")
    builder = SingleGPUModelBuilder(
        model_class_configurator=VideoDecoderConfigurator,
        model_path=checkpoint_path,
        model_sd_ops=VAE_DECODER_COMFY_KEYS_FILTER,
    )
    model = builder.build(device=device, dtype=dtype)
    model.eval()
    return model


# ─────────────────── 主流程 ───────────────────
@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Spatial Upsampler 独立测试 (模式B: 真实视频)")
    parser.add_argument("--input_video", type=str, default=DEFAULT_INPUT_VIDEO, help="输入视频路径")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT, help="主模型 checkpoint (含VAE)")
    parser.add_argument("--upsampler_path", type=str, default=DEFAULT_UPSAMPLER, help="Upsampler checkpoint")
    parser.add_argument("--output_dir", type=str, default="upsampler_test_outputs__from_guangfang_bu1e-5_ltx2_0316", help="输出目录")
    parser.add_argument("--low_res_h", type=int, default=352, help="低分辨率高度 (Stage1 输出)")
    parser.add_argument("--low_res_w", type=int, default=640, help="低分辨率宽度 (Stage1 输出)")
    parser.add_argument("--max_frames", type=int, default=33, help="最大帧数 (会裁剪到 1+8k)")
    parser.add_argument("--fps", type=float, default=12.0, help="输出视频帧率")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float32", "bfloat16", "float16"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, args.dtype)
    os.makedirs(args.output_dir, exist_ok=True)

    high_res_h = args.low_res_h * 2
    high_res_w = args.low_res_w * 2
    logger.info(f"低分辨率: {args.low_res_h}x{args.low_res_w}, 高分辨率: {high_res_h}x{high_res_w}")

    # ── Step 1: 读取视频 ──
    logger.info("=" * 60)
    logger.info("Step 1: 读取视频并准备低/高分辨率版本")

    low_res_video = read_video_frames(args.input_video, args.max_frames, args.low_res_h, args.low_res_w)
    high_res_video = read_video_frames(args.input_video, args.max_frames, high_res_h, high_res_w)
    low_res_video = low_res_video.to(device=device, dtype=dtype)
    high_res_video = high_res_video.to(device=device, dtype=dtype)

    logger.info(f"低分辨率视频: {low_res_video.shape}")
    logger.info(f"高分辨率视频: {high_res_video.shape}")

    # 保存 input 参考视频
    save_video(low_res_video.float(), os.path.join(args.output_dir, "1_input_low_res.mp4"), args.fps)
    save_video(high_res_video.float(), os.path.join(args.output_dir, "1_input_high_res_gt.mp4"), args.fps)

    # ── Step 2: VAE Encode ──
    logger.info("=" * 60)
    logger.info("Step 2: VAE Encode (低分辨率 → latent)")

    vae_encoder = load_vae_encoder(args.checkpoint, device, dtype)

    t0 = time.time()
    low_res_latent = vae_encoder(low_res_video)
    torch.cuda.synchronize()
    enc_time = time.time() - t0
    logger.info(f"低分辨率 latent shape: {low_res_latent.shape}, encode 耗时: {enc_time:.2f}s")

    # 也 encode 高分辨率视频作为 ground truth latent
    t0 = time.time()
    high_res_latent_gt = vae_encoder(high_res_video)
    torch.cuda.synchronize()
    enc_time = time.time() - t0
    logger.info(f"高分辨率 GT latent shape: {high_res_latent_gt.shape}, encode 耗时: {enc_time:.2f}s")

    # 保留 per_channel_statistics 引用, 后续 upsampler 需要
    per_channel_stats = vae_encoder.per_channel_statistics

    # ── Step 3: Spatial Upsampler ──
    logger.info("=" * 60)
    logger.info("Step 3: Spatial Upsampler 上采样")

    upsampler = load_upsampler(args.upsampler_path, device, dtype)

    t0 = time.time()
    upsampled_latent = upsample_video(low_res_latent, vae_encoder, upsampler)
    torch.cuda.synchronize()
    upsample_time = time.time() - t0
    logger.info(f"上采样后 latent shape: {upsampled_latent.shape}, 耗时: {upsample_time:.2f}s")

    # 释放 encoder 和 upsampler 节省显存
    del vae_encoder, upsampler
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    # ── Step 4: Latent 对比分析 ──
    logger.info("=" * 60)
    logger.info("Step 4: Latent 空间对比分析")

    mse_latent = F.mse_loss(upsampled_latent.float(), high_res_latent_gt.float()).item()
    cos_sim = F.cosine_similarity(
        upsampled_latent.float().flatten().unsqueeze(0),
        high_res_latent_gt.float().flatten().unsqueeze(0),
    ).item()
    logger.info(f"Upsampled vs GT latent — MSE: {mse_latent:.6f}, Cosine Similarity: {cos_sim:.6f}")

    # 也算一下 naive bilinear 上采样的 latent 作为 baseline
    naive_upsampled = F.interpolate(
        rearrange(low_res_latent, "b c f h w -> (b f) c h w"),
        scale_factor=2,
        mode="bilinear",
        align_corners=False,
    )
    naive_upsampled = rearrange(naive_upsampled, "(b f) c h w -> b c f h w", b=1)

    mse_naive = F.mse_loss(naive_upsampled.float(), high_res_latent_gt.float()).item()
    cos_sim_naive = F.cosine_similarity(
        naive_upsampled.float().flatten().unsqueeze(0),
        high_res_latent_gt.float().flatten().unsqueeze(0),
    ).item()
    logger.info(f"Naive bilinear vs GT latent — MSE: {mse_naive:.6f}, Cosine Similarity: {cos_sim_naive:.6f}")
    logger.info(f"Upsampler 相比 naive bilinear MSE 降低: {(1 - mse_latent / mse_naive) * 100:.1f}%")

    # ── Step 5: VAE Decode ──
    logger.info("=" * 60)
    logger.info("Step 5: VAE Decode → 视频")

    vae_decoder = load_vae_decoder(args.checkpoint, device, dtype)

    # decode 上采样后的 latent
    t0 = time.time()
    decoded_upsampled = vae_decoder(upsampled_latent)
    torch.cuda.synchronize()
    dec_time = time.time() - t0
    logger.info(f"Decode upsampled latent 耗时: {dec_time:.2f}s, shape: {decoded_upsampled.shape}")
    save_video(decoded_upsampled.float(), os.path.join(args.output_dir, "3_upsampled_decoded.mp4"), args.fps)

    # decode GT 高分辨率 latent (看 VAE 重建质量上限)
    decoded_gt = vae_decoder(high_res_latent_gt)
    save_video(decoded_gt.float(), os.path.join(args.output_dir, "4_high_res_gt_reconstructed.mp4"), args.fps)

    # decode 低分辨率 latent (baseline)
    decoded_low_res = vae_decoder(low_res_latent)
    save_video(decoded_low_res.float(), os.path.join(args.output_dir, "2_low_res_decoded.mp4"), args.fps)

    # decode naive bilinear 上采样的 latent
    decoded_naive = vae_decoder(naive_upsampled.to(dtype))
    save_video(decoded_naive.float(), os.path.join(args.output_dir, "5_naive_bilinear_decoded.mp4"), args.fps)

    del vae_decoder
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    # ── Step 6: 像素空间指标 ──
    logger.info("=" * 60)
    logger.info("Step 6: 像素空间质量指标")

    ref = high_res_video.float()
    up = decoded_upsampled.float()
    naive_dec = decoded_naive.float()
    gt_rec = decoded_gt.float()

    def compute_psnr(pred, target):
        mse = F.mse_loss(pred, target).item()
        if mse == 0:
            return float("inf")
        # 数据范围 [-1, 1], 所以 max_val = 2.0
        return 10 * np.log10(4.0 / mse)

    psnr_upsampled = compute_psnr(up, ref)
    psnr_naive = compute_psnr(naive_dec, ref)
    psnr_gt_rec = compute_psnr(gt_rec, ref)

    logger.info(f"PSNR (upsampled vs original):         {psnr_upsampled:.2f} dB")
    logger.info(f"PSNR (naive bilinear vs original):     {psnr_naive:.2f} dB")
    logger.info(f"PSNR (VAE reconstruct vs original):    {psnr_gt_rec:.2f} dB  (VAE 重建上限)")

    # ── 总结 ──
    logger.info("=" * 60)
    logger.info("测试完成! 输出文件:")
    logger.info(f"  1_input_low_res.mp4           — 低分辨率输入 ({args.low_res_h}x{args.low_res_w})")
    logger.info(f"  1_input_high_res_gt.mp4       — 高分辨率原始 GT ({high_res_h}x{high_res_w})")
    logger.info(f"  2_low_res_decoded.mp4         — 低分辨率 VAE 重建")
    logger.info(f"  3_upsampled_decoded.mp4       — Upsampler 上采样后 VAE 解码 ★")
    logger.info(f"  4_high_res_gt_reconstructed.mp4 — 高分辨率 VAE 重建 (质量上限)")
    logger.info(f"  5_naive_bilinear_decoded.mp4  — Naive bilinear 上采样 VAE 解码 (baseline)")
    logger.info(f"输出目录: {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
