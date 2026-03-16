#!/bin/bash

# 1. 环境配置
export CUDA_VISIBLE_DEVICES=6
source .venv/bin/activate

# 2. 路径配置 (确保路径正确)
CHECKPOINT="/picassox/intelligent-l20x-cpfs/segmentation/intern_segmentation/LTX-2.3/ltx-2.3-22b-dev.safetensors"
LORA="/picassox/intelligent-l20x-cpfs/segmentation/intern_segmentation/LTX-2.3/ltx-2.3-22b-distilled-lora-384.safetensors"
UPSAMPLER="/picassox/intelligent-l20x-cpfs/segmentation/intern_segmentation/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.0.safetensors"
GEMMA="/picassox/training-user-data/segmentation/intern_segmentation/zm18/LTX-2/text_encoder"

# 3. 选定的 6 个场景提示词 (符合 Cinematographer 风格)
PROMPTS=(
    "A weary cybernetic drifter walks briskly through a rain-slicked neon alleyway. He lowers his head against the drizzle, his metallic right hand adjusting a glowing blue interface on his neck. The background is a dense vertical city reflecting pink and teal light. The camera tracks him from a low side-angle. Cool blue ambient light is broken by rhythmic orange flashes."
    
    "An elderly horologist carefully inserts a microscopic gold gear into the heart of a skeletonized mechanical watch. His weathered fingers remain perfectly still as he uses brass tweezers to nudge the component into place. The background is a cluttered workbench. A macro lens stays tight on the watch movement. Warm candlelight casts dramatic shadows across his brow."
    
    "A grizzled outlaw halts abruptly in the center of a wind-swept, dusty frontier street. His right hand hovers inches above a worn mahogany holster, fingers twitching while his heavy poncho flaps violently in the gale. The background consists of a derelict saloon and a rolling tumbleweed. The camera looks through the outlaw's legs in a classic cowboy shot."
    
    "A lone astronaut in a dust-coated white EVA suit trudges heavily across a crimson, rocky planetary plain. He leaves deep, sharp footprints in the fine red sand with every step, his left hand gripping a flickering life-support monitor. The background is an endless expanse of orange dunes. The camera follows from behind in a wide-angle tracking shot."
    
    "A prima ballerina executes a series of rapid fouetté turns in the center of a vast, empty theatrical stage. Her white tulle tutu blurs into a spinning floral shape, and beads of sweat fly from her neck as her arms reach elegantly toward the ceiling. The background consists of heavy crimson curtains. The camera rotates dynamically around the dancer."
    
    "A vibrant green vine crawls slowly across the shattered glass of a skyscraper window and unfurls a single white blossom. The vine's tendrils grip the rusted metal frame, pulling upward toward the light. Below, the husks of rusted cars are being swallowed by tall, yellow grass. The camera executes a smooth focus pull from macro detail to wide vista."
)

# 4. 参数设置 (必须是 64 的倍数)
# 1280 是 64 的 20 倍
# 768  是 64 的 12 (720 不是 64 的倍数，最接近的是 704 或 768)
W=1280
H=768
NUM_FRAMES=81

mkdir -p ./outputs

# 5. 循环推理逻辑
for i in "${!PROMPTS[@]}"; do
    CURRENT_PROMPT="${PROMPTS[$i]}"
    OUTPUT_PATH="./outputs/scene_$i.mp4"
    
    echo "===================================================="
    echo "任务进度: $((i+1))/6"
    echo "正在生成分辨率: ${W}x${H}, 帧数: ${NUM_FRAMES}"
    echo "提示词: ${CURRENT_PROMPT:0:60}..."
    
    python -m ltx_pipelines.ti2vid_two_stages \
        --checkpoint-path "$CHECKPOINT" \
        --distilled-lora "$LORA" 0.8 \
        --spatial-upsampler-path "$UPSAMPLER" \
        --gemma-root "$GEMMA" \
        --prompt "$CURRENT_PROMPT" \
        --output-path "$OUTPUT_PATH" \
        --height "$H" \
        --width "$W" \
        --num-frames "$NUM_FRAMES"

    if [ $? -eq 0 ]; then
        echo "成功：场景 $i 已保存至 $OUTPUT_PATH"
    else
        echo "错误：场景 $i 推理失败，请检查显存 (OOM) 或路径。"
    fi
done

echo "所有批量推理任务已完成！"