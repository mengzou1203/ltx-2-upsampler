#!/bin/bash
# 批量测试两个模型，对6个视频进行对比
# 输出结构:
#   comparison_results/
#     guanfang/
#       1_input_low_res/          scene_0.mp4 ~ scene_5.mp4
#       1_input_high_res_gt/      scene_0.mp4 ~ scene_5.mp4
#       2_low_res_decoded/        ...
#       3_upsampled_decoded/      ...
#       4_high_res_gt_reconstructed/  ...
#       5_naive_bilinear_decoded/     ...
#     ours/
#       (同样结构)

set -e

BASE_DIR="/picassox/intelligent-l20x-cpfs/segmentation/intern_segmentation/zm18/LTX-2"
VIDEO_DIR="${BASE_DIR}/outputs"
OUTPUT_BASE="${BASE_DIR}/comparison_results"
CHECKPOINT="/picassox/training-user-data/segmentation/intern_segmentation/zm18/LTX-2/ltx-2-19b-dev.safetensors"

# 两个模型: 名称 -> 路径
MODEL_GUANFANG="${BASE_DIR}/upsampler_training_outputs_ltx_2_0313_from_guanfang/upsampler_step_010000.safetensors"
MODEL_OURS="${BASE_DIR}/upsampler_training_outputs_ltx_2_0313_1e-5/upsampler_step_010000.safetensors"

# 模型列表 (名称 路径)
MODEL_NAMES=("from_guanfang" "ours")
MODEL_PATHS=("${MODEL_GUANFANG}" "${MODEL_OURS}")

# 6个视频
VIDEOS=(scene_0 scene_1 scene_2 scene_3 scene_4 scene_5)

# 输出类型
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
for i in 0 1; do
    model_name="${MODEL_NAMES[$i]}"
    for type_name in "${TYPES[@]}"; do
        mkdir -p "${OUTPUT_BASE}/${model_name}/${type_name}"
    done
done

# 临时输出目录
TMP_OUT="${BASE_DIR}/_tmp_test_output"

# 对每个模型、每个视频运行测试
for i in 0 1; do
    model_name="${MODEL_NAMES[$i]}"
    model_path="${MODEL_PATHS[$i]}"
    echo ""
    echo "###############################################"
    echo "# 模型: ${model_name}"
    echo "# 路径: ${model_path}"
    echo "###############################################"

    for video in "${VIDEOS[@]}"; do
        echo ""
        echo "========== 测试: ${model_name} + ${video} =========="

        rm -rf "${TMP_OUT}"
        mkdir -p "${TMP_OUT}"

        python "${BASE_DIR}/test_spatial_upsampler.py" \
            --input_video "${VIDEO_DIR}/${video}.mp4" \
            --upsampler_path "${model_path}" \
            --checkpoint "${CHECKPOINT}" \
            --output_dir "${TMP_OUT}"

        # 把每种类型的输出移动到对应文件夹，命名为 scene_X.mp4
        for type_name in "${TYPES[@]}"; do
            src="${TMP_OUT}/${type_name}.mp4"
            dst="${OUTPUT_BASE}/${model_name}/${type_name}/${video}.mp4"
            if [ -f "${src}" ]; then
                cp "${src}" "${dst}"
                echo "  -> ${dst}"
            else
                echo "  [WARN] 未找到: ${src}"
            fi
        done

        rm -rf "${TMP_OUT}"
    done
done

echo ""
echo "========== 全部完成! =========="
echo "结果目录: ${OUTPUT_BASE}"
echo ""
echo "目录结构:"
for i in 0 1; do
    model_name="${MODEL_NAMES[$i]}"
    echo "  ${model_name}/"
    for type_name in "${TYPES[@]}"; do
        count=$(ls "${OUTPUT_BASE}/${model_name}/${type_name}/"*.mp4 2>/dev/null | wc -l)
        echo "    ${type_name}/ (${count} videos)"
    done
done
