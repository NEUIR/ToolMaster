from datasets import concatenate_datasets
from trl import GRPOConfig

import verifiers as vf
from verifiers.tools import search, python, ask
from verifiers.utils import preprocess_dataset

import json, os,debugpy
"""
Multi-GPU training (single node, 4 training + 4 inference)

CUDA_VISIBLE_DEVICES=0,1,2,3 python verifiers/inference/vllm_serve.py --model 'Qwen/Qwen2.5-7B-Instruct' \
    --tensor_parallel_size 4 --max_model_len 8192 --dtype bfloat16 \
    --gpu_memory_utilization 0.9 --enable_prefix_caching True \
    --host 0.0.0.0 --port 8000

CUDA_VISIBLE_DEVICES=4,5,6,7 accelerate launch --config-file configs/zero3.yaml verifiers/examples/math_train.py
"""



TOOL_PROMPT_NEW_2 = """
You are a smart assistant capable of utilizing provided tools to answer users' questions. Follow this process to solve problems:

  1. Create a global plan for the query.
  2. Execute each step in the plan:
     * Record your thought process, formatted as `<think></think>`.
     * Call the appropriate tool by providing its name and parameters in JSON format, For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:<tool_call>{{"name": <function-name>, "arguments": <args-json-object>}}</tool_call>
     * Get the result returned by the tool, formatted as `<tool_response></tool_response>`.
  3. After completing all steps, provide the final answer, formatted as `<answer></answer>`.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{0}
</tools>

Remember to strictly follow the specified formats for each step.
"""



if __name__ == "__main__":

    token = os.environ.get("API_KEY", None)
    base_url = os.environ.get("BASE_URL", None)
    if token is None or base_url is None:
        raise ValueError("API_KEY and BASE_URL environment variables must be set.")
    dataset = preprocess_dataset("ToolBench", "train")
    eval_dataset = preprocess_dataset("ToolBench", "validation")

    model_name = "path_to_sft_model"

    vf_env = vf.ToolbenchEnv(
        dataset=dataset,
        eval_dataset=eval_dataset,
        system_prompt=TOOL_PROMPT_NEW_2,
        few_shot=[],
        max_steps=10,
        model_name=model_name,
    )
    print(vf_env.system_prompt)


    model, tokenizer = vf.get_model_and_tokenizer(model_name)
    run_name = "toolbench-grpo_all" + model_name.split("/")[-1].lower()


    training_args=GRPOConfig(
        output_dir=f"outputs/{run_name}",
        run_name=run_name,
        learning_rate=1e-6,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=10,
        num_train_epochs=1,
        temperature=1.0,
        max_steps=-1,
        bf16=True,
        max_grad_norm=0.1,
        num_iterations=2,
        beta=0.002,
        max_prompt_length=1024,
        max_completion_length=12288,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        num_generations=4,
        gradient_accumulation_steps=2,
        gradient_checkpointing=True,
        eval_strategy="no",
        eval_steps=100,
        eval_accumulation_steps=1,
        eval_on_start=False,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=2,
        save_only_model=True,
        use_vllm=True,
        vllm_server_host="127.0.0.1", # replace with your inference server's host for multi-node setups
        vllm_server_port=8459,
        vllm_gpu_memory_utilization=0.9,
        logging_steps=1,
        num_completions_to_print=4,
        log_on_each_node=False,
        log_completions=True,
        report_to="wandb",
        reward_weights=vf_env.get_reward_weights(),
    )
    trainer = vf.GRPOEnvTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=vf_env.get_reward_funcs(),
        env=vf_env,
        args=training_args,
        train_dataset=vf_env.get_dataset(),
        eval_dataset=vf_env.get_eval_dataset()
    )
    trainer.train(resume_from_checkpoint = False) 