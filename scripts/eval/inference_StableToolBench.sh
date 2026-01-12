export CUDA_VISIBLE_DEVICES=7
export NCCL_P2P_LEVEL=NVL
export TOOLBENCH_KEY='your toolbench api key'

python src/eval/infer_stb.py \
    --model_path "toolmaster model path"
