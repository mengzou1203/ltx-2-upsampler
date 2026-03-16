"""
Training script for LTX-2 Spatial Upsampler.

Trains a lightweight convolutional network (LatentUpsampler) to perform 2x spatial
upsampling in VAE latent space. The training objective is:

    Input: low-resolution latent (from downscaled video)
    Target: high-resolution latent (from original video)
    Loss: MSE in un-normalized latent space

Usage:
    python train_spatial_upsampler.py \
        --video_dir /path/to/videos \
        --checkpoint /path/to/ltx2_checkpoint.safetensors \
        --output_dir upsampler_training_outputs \
        --steps 10000
"""

import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '6'

import argparse
import glob
import json
import logging
import random
import sys
import time
from pathlib import Path

import av
import numpy as np
import safetensors.torch
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Add ltx-core to path
LTX2_ROOT = Path(__file__).parent
sys.path.insert(0, str(LTX2_ROOT / "packages" / "ltx-core" / "src"))

from ltx_core.loader.single_gpu_model_builder import SingleGPUModelBuilder
from ltx_core.model.upsampler.model import LatentUpsampler
from ltx_core.model.upsampler.model_configurator import LatentUpsamplerConfigurator
from ltx_core.model.video_vae.model_configurator import (
    VAE_ENCODER_COMFY_KEYS_FILTER,
    VideoEncoderConfigurator,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv"}


# =============================================================================
# Dataset
# =============================================================================


class VideoLatentPairDataset(Dataset):
    """
    Dataset that loads videos and returns (low_res, high_res) frame pairs.

    For each sample:
    1. Randomly pick a video file
    2. Randomly sample a contiguous clip of `num_frames` frames (must satisfy 1+8k)
    3. Resize to high_res and low_res (high_res / scale)
    4. Return tensors in [-1, 1] range with shape [3, F, H, W]
    """

    def __init__(
        self,
        video_dir: str,
        high_res_h: int = 704,
        high_res_w: int = 1280,
        scale: int = 2,
        num_frames: int = 9,
        num_samples: int = 10000,
    ):
        self.video_dir = video_dir
        self.high_res_h = high_res_h
        self.high_res_w = high_res_w
        self.low_res_h = high_res_h // scale
        self.low_res_w = high_res_w // scale
        self.num_frames = num_frames
        self.num_samples = num_samples

        # Scan for video files
        self.video_files = []
        for ext in VIDEO_EXTENSIONS:
            self.video_files.extend(glob.glob(os.path.join(video_dir, f"*{ext}")))
            self.video_files.extend(glob.glob(os.path.join(video_dir, f"**/*{ext}"), recursive=True))
        self.video_files = sorted(set(self.video_files))

        if not self.video_files:
            raise ValueError(f"No video files found in {video_dir}")

        logger.info(f"Found {len(self.video_files)} video files in {video_dir}")

    def __len__(self):
        return self.num_samples

    def _read_video_frames(self, video_path: str) -> np.ndarray | None:
        """Read random contiguous frames from a video using PyAV.
        Returns array of shape [F, H, W, 3] in uint8, or None on failure.
        """
        try:
            container = av.open(video_path)
            stream = container.streams.video[0]
            total_frames = stream.frames
            if total_frames == 0:
                # Estimate from duration
                duration = float(stream.duration * stream.time_base)
                fps = float(stream.average_rate or stream.guessed_rate or 30)
                total_frames = int(duration * fps)

            if total_frames < self.num_frames:
                container.close()
                return None

            start_frame = random.randint(0, max(0, total_frames - self.num_frames))

            # Seek and decode
            fps = float(stream.average_rate or stream.guessed_rate or 30)
            seek_ts = int(start_frame / fps / stream.time_base)
            container.seek(seek_ts, stream=stream)

            frames = []
            for frame in container.decode(video=0):
                if len(frames) >= self.num_frames:
                    break
                frames.append(frame.to_ndarray(format="rgb24"))

            container.close()

            if len(frames) < self.num_frames:
                return None

            return np.stack(frames[: self.num_frames])  # [F, H, W, 3]
        except Exception as e:
            logger.debug(f"Failed to read {video_path}: {e}")
            return None

    def _resize_frames(self, frames: np.ndarray, h: int, w: int) -> torch.Tensor:
        """Resize frames to target resolution.
        Args:
            frames: [F, H_orig, W_orig, 3] uint8
        Returns:
            tensor [3, F, H, W] float32 in [-1, 1]
        """
        # Convert to tensor: [F, 3, H, W]
        t = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0  # [0, 1]
        # Resize each frame
        t = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)
        # Normalize to [-1, 1]
        t = t * 2.0 - 1.0
        # Rearrange to [3, F, H, W]
        t = t.permute(1, 0, 2, 3)
        return t

    def __getitem__(self, idx):
        # Try random videos until we get valid frames
        max_retries = 50
        for _ in range(max_retries):
            video_path = random.choice(self.video_files)
            frames = self._read_video_frames(video_path)
            if frames is not None:
                break
        else:
            raise RuntimeError(f"Failed to load valid video frames after {max_retries} retries")

        high_res = self._resize_frames(frames, self.high_res_h, self.high_res_w)
        low_res = self._resize_frames(frames, self.low_res_h, self.low_res_w)

        return low_res, high_res  # each [3, F, H, W]


# =============================================================================
# Model Loading
# =============================================================================


def load_vae_encoder(checkpoint_path: str, device: torch.device, dtype: torch.dtype):
    """Load the VAE encoder using SingleGPUModelBuilder."""
    logger.info(f"Loading VAE encoder from {checkpoint_path}...")
    encoder = SingleGPUModelBuilder(
        model_path=checkpoint_path,
        model_class_configurator=VideoEncoderConfigurator,
        model_sd_ops=VAE_ENCODER_COMFY_KEYS_FILTER,
    ).build(device=device, dtype=dtype)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    logger.info("VAE encoder loaded and frozen.")
    return encoder


def create_upsampler(
    upsampler_ckpt: str | None = None,
    device: torch.device = torch.device("cuda"),
    dtype: torch.dtype = torch.bfloat16,
    config: dict | None = None,
) -> LatentUpsampler:
    """Create or load upsampler model."""
    if upsampler_ckpt is not None:
        logger.info(f"Loading upsampler from {upsampler_ckpt}...")
        upsampler = SingleGPUModelBuilder(
            model_path=upsampler_ckpt,
            model_class_configurator=LatentUpsamplerConfigurator,
        ).build(device=device, dtype=dtype)
    else:
        if config is None:
            config = {
                "in_channels": 128,
                "mid_channels": 1024,
                "num_blocks_per_stage": 4,
                "dims": 3,
                "spatial_upsample": True,
                "temporal_upsample": False,
                "spatial_scale": 2.0,
                "rational_resampler": True,
            }
        logger.info(f"Creating new upsampler with config: {config}")
        upsampler = LatentUpsamplerConfigurator.from_config(config)
        upsampler = upsampler.to(device=device, dtype=dtype)

    num_params = sum(p.numel() for p in upsampler.parameters())
    trainable_params = sum(p.numel() for p in upsampler.parameters() if p.requires_grad)
    logger.info(f"Upsampler parameters: {num_params:,} total, {trainable_params:,} trainable")
    return upsampler


# =============================================================================
# Checkpoint Save / Load
# =============================================================================


def save_upsampler_checkpoint(
    upsampler: LatentUpsampler,
    optimizer: torch.optim.Optimizer,
    step: int,
    output_dir: str,
    config: dict,
):
    """Save upsampler weights (safetensors) and optimizer state (pt)."""
    os.makedirs(output_dir, exist_ok=True)

    # Save model weights in safetensors format with config metadata
    model_path = os.path.join(output_dir, f"upsampler_step_{step:06d}.safetensors")
    state_dict = {k: v.contiguous().clone() for k, v in upsampler.state_dict().items()}
    metadata = {"config": json.dumps(config)}
    safetensors.torch.save_file(state_dict, model_path, metadata=metadata)
    logger.info(f"Saved model checkpoint: {model_path}")

    # Save optimizer state
    opt_path = os.path.join(output_dir, f"optimizer_step_{step:06d}.pt")
    torch.save(
        {
            "optimizer_state_dict": optimizer.state_dict(),
            "step": step,
        },
        opt_path,
    )
    logger.info(f"Saved optimizer state: {opt_path}")

    # Save a "latest" symlink/copy for easy resume
    latest_model = os.path.join(output_dir, "upsampler_latest.safetensors")
    latest_opt = os.path.join(output_dir, "optimizer_latest.pt")
    if os.path.islink(latest_model) or os.path.exists(latest_model):
        os.remove(latest_model)
    if os.path.islink(latest_opt) or os.path.exists(latest_opt):
        os.remove(latest_opt)
    os.symlink(os.path.basename(model_path), latest_model)
    os.symlink(os.path.basename(opt_path), latest_opt)


# =============================================================================
# Training Loop
# =============================================================================


def train(args):
    device = torch.device("cuda")
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    dtype = dtype_map[args.dtype]

    # Upsampler config (used for saving metadata)
    upsampler_config = {
        "in_channels": 128,
        "mid_channels": args.mid_channels,
        "num_blocks_per_stage": args.num_blocks_per_stage,
        "dims": args.dims,
        "spatial_upsample": True,
        "temporal_upsample": False,
        "spatial_scale": float(args.scale),
        "rational_resampler": args.rational_resampler,
        "residual_init": args.residual_init,
    }

    # Load models
    vae_encoder = load_vae_encoder(args.checkpoint, device, dtype)
    upsampler = create_upsampler(
        upsampler_ckpt=args.upsampler_ckpt,
        device=device,
        dtype=dtype,
        config=upsampler_config,
    )
    upsampler.train()

    # Dataset and DataLoader
    dataset = VideoLatentPairDataset(
        video_dir=args.video_dir,
        high_res_h=args.high_res_h,
        high_res_w=args.high_res_w,
        scale=args.scale,
        num_frames=args.num_frames,
        num_samples=args.steps * args.batch_size,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    # Optimizer
    optimizer = torch.optim.AdamW(upsampler.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Optional: LR scheduler
    scheduler = None
    if args.lr_warmup_steps > 0:
        def lr_lambda(step):
            if step < args.lr_warmup_steps:
                return step / args.lr_warmup_steps
            return 1.0
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Resume optimizer if provided
    if args.resume_optimizer:
        logger.info(f"Resuming optimizer from {args.resume_optimizer}")
        opt_state = torch.load(args.resume_optimizer, map_location=device, weights_only=True)
        optimizer.load_state_dict(opt_state["optimizer_state_dict"])
        start_step = opt_state.get("step", 0)
        logger.info(f"Resumed from step {start_step}")
    else:
        start_step = 0

    # TensorBoard
    tb_writer = None
    if args.use_tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
            tb_writer = SummaryWriter(log_dir=os.path.join(args.output_dir, "tb_logs"))
            logger.info("TensorBoard logging enabled.")
        except ImportError:
            logger.warning("tensorboard not installed, skipping TensorBoard logging.")

    os.makedirs(args.output_dir, exist_ok=True)

    # GradScaler for mixed precision training
    use_amp = dtype != torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and dtype == torch.float16))

    logger.info("=" * 60)
    logger.info("Starting Spatial Upsampler Training")
    logger.info(f"  High resolution: {args.high_res_h} x {args.high_res_w}")
    logger.info(f"  Low resolution:  {args.high_res_h // args.scale} x {args.high_res_w // args.scale}")
    logger.info(f"  Scale factor:    {args.scale}x")
    logger.info(f"  Num frames:      {args.num_frames}")
    logger.info(f"  Batch size:      {args.batch_size}")
    logger.info(f"  Learning rate:   {args.lr}")
    logger.info(f"  Total steps:     {args.steps}")
    logger.info(f"  Dtype:           {args.dtype}")
    logger.info(f"  Output dir:      {args.output_dir}")
    logger.info("=" * 60)

    data_iter = iter(dataloader)
    step = start_step

    while step < args.steps:
        step_start = time.time()

        # Get batch
        try:
            low_res_video, high_res_video = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            low_res_video, high_res_video = next(data_iter)

        # Move to device: [B, 3, F, H, W]
        low_res_video = low_res_video.to(device=device, dtype=dtype)
        high_res_video = high_res_video.to(device=device, dtype=dtype)

        # Add batch dim for VAE: [B, 3, F, H, W] - already correct shape

        # VAE encode (frozen, no grad)
        with torch.no_grad():
            low_latent = vae_encoder(low_res_video)   # [B, 128, F', H'/32, W'/32]
            high_latent = vae_encoder(high_res_video)  # [B, 128, F', H'/32, W'/32]

            # Un-normalize both latents
            low_latent_unnorm = vae_encoder.per_channel_statistics.un_normalize(low_latent)
            high_latent_unnorm = vae_encoder.per_channel_statistics.un_normalize(high_latent)

        # Upsampler forward
        with torch.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
            pred = upsampler(low_latent_unnorm)
            loss = F.mse_loss(pred, high_latent_unnorm)

        # Backward
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        if args.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(upsampler.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        if scheduler is not None:
            scheduler.step()

        step += 1
        step_time = time.time() - step_start

        # Logging
        if step % args.log_interval == 0 or step == 1:
            lr_current = optimizer.param_groups[0]["lr"]
            gpu_mem = torch.cuda.max_memory_allocated() / 1024**3
            logger.info(
                f"Step {step}/{args.steps} | "
                f"Loss: {loss.item():.6f} | "
                f"LR: {lr_current:.2e} | "
                f"Time: {step_time:.2f}s | "
                f"GPU Mem: {gpu_mem:.1f}GB"
            )
            if tb_writer is not None:
                tb_writer.add_scalar("train/loss", loss.item(), step)
                tb_writer.add_scalar("train/lr", lr_current, step)
                tb_writer.add_scalar("train/step_time", step_time, step)
                tb_writer.add_scalar("train/gpu_memory_gb", gpu_mem, step)

        # Save checkpoint
        if step % args.save_interval == 0 or step == args.steps:
            save_upsampler_checkpoint(upsampler, optimizer, step, args.output_dir, upsampler_config)

    logger.info("Training complete!")
    if tb_writer is not None:
        tb_writer.close()


# =============================================================================
# CLI
# =============================================================================


def parse_args():
    parser = argparse.ArgumentParser(description="Train LTX-2 Spatial Upsampler")

    # Required
    parser.add_argument("--video_dir", type=str, required=True, help="Directory containing training videos")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to LTX-2 safetensors checkpoint (for VAE encoder)",
    )

    # Model
    parser.add_argument("--upsampler_ckpt", type=str, default=None, help="Path to existing upsampler checkpoint (resume/finetune)")
    parser.add_argument("--resume_optimizer", type=str, default=None, help="Path to optimizer state .pt file to resume from")
    parser.add_argument("--mid_channels", type=int, default=1024, help="Upsampler mid channels (official: 1024)")
    parser.add_argument("--num_blocks_per_stage", type=int, default=4, help="Number of ResBlocks per stage")
    parser.add_argument("--dims", type=int, default=3, choices=[2, 3], help="Convolution dimensions (official: 3)")
    parser.add_argument("--rational_resampler", action="store_true", default=True, help="Use SpatialRationalResampler (official: True)")
    parser.add_argument("--no_rational_resampler", action="store_false", dest="rational_resampler", help="Use plain PixelShuffle instead")
    parser.add_argument("--residual_init", action="store_true", default=False, help="Enable global residual connection (output = bilinear_baseline + learned_residual) with zero-init final conv")

    # Resolution
    parser.add_argument("--high_res_h", type=int, default=704, help="High resolution height")
    parser.add_argument("--high_res_w", type=int, default=1280, help="High resolution width")
    parser.add_argument("--scale", type=int, default=2, help="Upsampling scale factor")
    parser.add_argument("--num_frames", type=int, default=9, help="Number of frames per clip (must be 1+8k)")

    # Training
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--steps", type=int, default=10000, help="Total training steps")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping norm (0 to disable)")
    parser.add_argument("--lr_warmup_steps", type=int, default=0, help="LR warmup steps")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers")

    # Output
    parser.add_argument("--output_dir", type=str, default="upsampler_training_outputs", help="Output directory")
    parser.add_argument("--save_interval", type=int, default=1000, help="Save checkpoint every N steps")
    parser.add_argument("--log_interval", type=int, default=50, help="Log every N steps")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])

    # Optional
    parser.add_argument("--use_tensorboard", action="store_true", help="Enable TensorBoard logging")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Set seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Validate num_frames
    if (args.num_frames - 1) % 8 != 0:
        logger.error(f"num_frames must satisfy 1+8k, got {args.num_frames}")
        sys.exit(1)

    # Validate resolution
    if args.high_res_h % 32 != 0 or args.high_res_w % 32 != 0:
        logger.error(f"Resolution must be divisible by 32, got {args.high_res_h}x{args.high_res_w}")
        sys.exit(1)

    low_h, low_w = args.high_res_h // args.scale, args.high_res_w // args.scale
    if low_h % 32 != 0 or low_w % 32 != 0:
        logger.error(
            f"Low resolution ({low_h}x{low_w}) must also be divisible by 32. "
            f"Adjust high_res or scale."
        )
        sys.exit(1)

    train(args)
