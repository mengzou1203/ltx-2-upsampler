#!/usr/bin/env python3
"""
LTX-2 Two-Stage Text/Image-to-Video Inference Script
"""

import torch
from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps
from ltx_pipelines.ti2vid_two_stages import TI2VidTwoStagesPipeline
from ltx_core.components.guiders import MultiModalGuiderParams
from ltx_pipelines.utils.media_io import encode_video
from ltx_pipelines.utils.constants import AUDIO_SAMPLE_RATE
from ltx_core.model.video_vae import TilingConfig, get_video_chunks_number


def main():
    # Check GPU availability
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Current CUDA device: {torch.cuda.current_device()}")
        print(f"Device name: {torch.cuda.get_device_name(0)}")
        print(f"Device count: {torch.cuda.device_count()}")
    else:
        print("⚠️  WARNING: CUDA not available, will run on CPU (very slow!)")
    print()
    # Model paths
    checkpoint_path = "/picassox/intelligent-l20x-cpfs/segmentation/intern_segmentation/LTX-2.3/ltx-2.3-22b-dev.safetensors"
    distilled_lora_path = "/picassox/intelligent-l20x-cpfs/segmentation/intern_segmentation/LTX-2.3/ltx-2.3-22b-distilled-lora-384.safetensors"
    spatial_upsampler_path = "/picassox/intelligent-l20x-cpfs/segmentation/intern_segmentation/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.0.safetensors"
    gemma_root = "/picassox/training-user-data/segmentation/intern_segmentation/zm18/LTX-2/text_encoder"

    # Distilled LoRA configuration
    distilled_lora = [
        LoraPathStrengthAndSDOps(
            distilled_lora_path,
            0.8,  # LoRA strength
            LTXV_LORA_COMFY_RENAMING_MAP
        ),
    ]

    # Initialize pipeline
    print("Initializing pipeline...")
    pipeline = TI2VidTwoStagesPipeline(
        checkpoint_path=checkpoint_path,
        distilled_lora=distilled_lora,
        spatial_upsampler_path=spatial_upsampler_path,
        gemma_root=gemma_root,
        loras=[],  # Additional LoRAs can be added here
        fp8transformer=False,  # Set to True for lower memory usage
    )

    # Video guider parameters
    video_guider_params = MultiModalGuiderParams(
        cfg_scale=3.0,           # Classifier-Free Guidance scale
        stg_scale=1.0,           # Spatio-Temporal Guidance scale
        rescale_scale=0.7,       # Rescale to prevent over-saturation
        modality_scale=3.0,      # Modality CFG for audio-visual sync
        skip_step=0,             # Skip guidance every N steps (0 = never skip)
        stg_blocks=[29],         # Transformer blocks to perturb for STG
    )

    # Audio guider parameters
    audio_guider_params = MultiModalGuiderParams(
        cfg_scale=7.0,           # Higher CFG for stronger prompt adherence
        stg_scale=1.0,
        rescale_scale=0.7,
        modality_scale=3.0,
        skip_step=0,
        stg_blocks=[29],
    )

    # Generation parameters
    prompt = "A beautiful sunset over the ocean"
    negative_prompt = ""  # Negative prompt for guidance
    output_path = "output2.mp4"
    seed = 42
    height = 704
    width = 1280
    num_frames = 81
    frame_rate = 25.0
    num_inference_steps = 40

    # Optional: Image conditioning
    # images = [("input_image.jpg", 0, 1.0)]  # (path, frame_index, strength)
    images = []

    # Tiling configuration for VAE decoding
    tiling_config = TilingConfig.default()
    video_chunks_number = get_video_chunks_number(num_frames, tiling_config)

    print(f"Generating video with prompt: '{prompt}'")
    print(f"Output will be saved to: {output_path}")
    print(f"Resolution: {width}x{height}, Frames: {num_frames}, FPS: {frame_rate}")
    print(f"Inference steps: {num_inference_steps}, Seed: {seed}")

    # Run inference
    video, audio = pipeline(
        prompt=prompt,
        negative_prompt=negative_prompt,
        seed=seed,
        height=height,
        width=width,
        num_frames=num_frames,
        frame_rate=frame_rate,
        num_inference_steps=num_inference_steps,
        video_guider_params=video_guider_params,
        audio_guider_params=audio_guider_params,
        images=images,
        tiling_config=tiling_config,
    )

    # Save video with audio
    print("\nEncoding and saving video...")
    encode_video(
        video=video,
        fps=frame_rate,
        audio=audio,
        audio_sample_rate=AUDIO_SAMPLE_RATE,
        output_path=output_path,
        video_chunks_number=video_chunks_number,
    )

    print(f"\n✅ Video generation complete! Saved to: {output_path}")


if __name__ == "__main__":
    main()
