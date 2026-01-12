export CUDA_VISIBLE_DEVICES=0,1
export NCCL_P2P_LEVEL="NVL"

python ./src/verifiers/inference/vllm_serve.py --model "path_to_sft_model" --tensor_parallel_size 2 --max_model_len  32768  --gpu_memory_utilization 0.90 --port 8459 --enable_prefix_caching True