#!/bin/bash
# 单独测试原始官方 upsampler 模型，6个视频
# 输出到 comparison_results/ori_guanfang/

set -e

BASE_DIR="/picassox/intelligent-l20x-cpfs/segmentation/intern_segmentation/zm18/LTX-2"
VIDEO_DIR="${BASE_DIR}/outputs"
OUTPUT_BASE="${BASE_DIR}/comparison_results"
CHECKPOINT="/picassox/training-user-data/segmentation/intern_segmentation/zm18/LTX-2/ltx-2-19b-dev.safetensors"
MODEL_PATH="/picassox/training-user-data/segmentation/intern_segmentation/zm18/LTX-2/ltx-2-spatial-upscaler-x2-1.0.safetensors"
MODEL_NAME="ori_guanfang"

VIDEOS=(scene_0 scene_1 scene_2 scene_3 scene_4 scene_5)

TYPES=(
    "1_input_low_res"
    "1_input_high_res_gt"
    "2_low_res_decoded"
    "3_upsampled_decoded"
    "4_high_res_gt_reconstructed"
    "5_naive_bilinear_decoded"
)

# 创建目录结构
echo "========== 创建目录结构 =========="
for type_name in "${TYPES[@]}"; do
    mkdir -p "${OUTPUT_BASE}/${MODEL_NAME}/${type_name}"
done

TMP_OUT="${BASE_DIR}/_tmp_test_output"

echo ""
echo "###############################################"
echo "# 模型: ${MODEL_NAME}"
echo "# 路径: ${MODEL_PATH}"
echo "###############################################"

for video in "${VIDEOS[@]}"; do
    echo ""
    echo "========== 测试: ${MODEL_NAME} + ${video} =========="

    rm -rf "${TMP_OUT}"
    mkdir -p "${TMP_OUT}"

    python "${BASE_DIR}/test_spatial_upsampler.py" \
        --input_video "${VIDEO_DIR}/${video}.mp4" \
        --upsampler_path "${MODEL_PATH}" \
        --checkpoint "${CHECKPOINT}" \
        --output_dir "${TMP_OUT}"

    for type_name in "${TYPES[@]}"; do
        src="${TMP_OUT}/${type_name}.mp4"
        dst="${OUTPUT_BASE}/${MODEL_NAME}/${type_name}/${video}.mp4"
        if [ -f "${src}" ]; then
            cp "${src}" "${dst}"
            echo "  -> ${dst}"
        else
            echo "  [WARN] 未找到: ${src}"
        fi
    done

    rm -rf "${TMP_OUT}"
done

echo ""
echo "========== 全部完成! =========="
echo "结果目录: ${OUTPUT_BASE}/${MODEL_NAME}"
echo ""
echo "目录结构:"
echo "  ${MODEL_NAME}/"
for type_name in "${TYPES[@]}"; do
    count=$(ls "${OUTPUT_BASE}/${MODEL_NAME}/${type_name}/"*.mp4 2>/dev/null | wc -l)
    echo "    ${type_name}/ (${count} videos)"
done
