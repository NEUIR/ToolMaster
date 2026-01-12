
export NCCL_P2P_LEVEL="NVL"
export CUDA_VISIBLE_DEVICES=4,6


export MODEL_PATH="Qwen2.5-7B-Instruct"
export MODEL_TYPE="qwen2.5"
export OUTPUT_DIR="./ckpts"
export WANDB_PROJECT="SFT-Qwen2.5"
export WANDB_RUN_NAME="sft-Qwen2.5"


torchrun \
    --nproc_per_node 2 \
    --nnodes 1 \
    --node_rank 0 \
    --master_addr localhost \
    --master_port 6601 \
    src/sft/train_sft.py \
   --model_name_or_path ${MODEL_PATH} \
    --data_path data/for_sft/G123_sft_train_data.json \
    --bf16 True \
    --output_dir ${OUTPUT_DIR}/${MODEL_TYPE} \
    --report_to "wandb" \
    --run_name ${WANDB_RUN_NAME} \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 16 \
    --eval_strategy "steps" \
    --eval_steps 10 \
    --save_strategy "steps" \
    --save_steps 10 \
    --metric_for_best_model "eval_loss" \
    --save_total_limit 4 \
    --learning_rate 1e-5 \
    --weight_decay 0.1 \
    --warmup_ratio 0.04 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --model_max_length 8192 \
    --gradient_checkpointing True \
    --lazy_preprocess False \
    --deepspeed scripts/train/config/sft/stage3-cosine.json \
    --save_only_model True
