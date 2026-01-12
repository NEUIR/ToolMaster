export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_P2P_LEVEL="NVL"
export NCCL_DEBUG=WARN
export CUDA_VISIBLE_DEVICES=2,3
export API_KEY="your api key here"
export BASE_URL="base url for deepseek api here"
export TOOLBENCH_KEY="your toolbench api key here"
accelerate launch --num-processes 2 --config-file scripts/train/configs/zero3-rl.yaml src/verifiers/examples/toolbench_train.py 
