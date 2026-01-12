export CUDA_VISIBLE_DEVICES=7
export NCCL_P2P_LEVEL=NVL
export TMDB_API_KEY="your tmdb api key"

python src/eval/infer_tmdb.py \
    --model_path "toolmaster model path"