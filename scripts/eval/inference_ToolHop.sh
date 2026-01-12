export CUDA_VISIBLE_DEVICES=7
export NCCL_P2P_LEVEL=NVL

python ./src/eval/infer_toolhop.py \
    --model_path "toolmaster model path"