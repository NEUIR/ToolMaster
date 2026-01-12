from abc import abstractmethod
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import random
import time
import requests
from typing import List, Dict, Sequence, Any, Union, Tuple

from accelerate import Accelerator

from verifiers.inference.vllm_client import VLLMClient
from datasets import Dataset
from pydantic import BaseModel
from ..imports import LLM, SamplingParams  # type: ignore
from verifiers.inference.vllm_client import VLLMClient
from transformers import AutoTokenizer

from verifiers.envs.environment import Environment
from verifiers.utils import format_dataset

# --- 请在这里配置你的服务器地址 ---
HOST = "127.0.0.1"
PORT = 12345
BASE_URL = f"http://{HOST}:{PORT}"
# -----------------------------------

def check_cache_model_status():
    """检查 vLLM 模型的当前状态（睡眠或唤醒）。"""
    try:
        response = requests.get(f"{BASE_URL}/is_sleeping")
        response.raise_for_status()
        is_sleeping = response.json().get("is_sleeping")
        status = "睡眠中 (Sleeping)" if is_sleeping else "唤醒状态 (Awake)"
        print(f"✅ 当前模型状态: {status}")
        return is_sleeping
    except requests.exceptions.RequestException as e:
        print(f"❌ 无法连接到服务器或检查状态失败: {e}")
        print("   请确认 vLLM 服务器正在运行，并且已启用开发模式。")
        return None

def put_cache_model_to_sleep(retries: int = 3, delay: float = 2.0):
    """发送命令让模型进入睡眠模式，失败时自动重试。"""
    print("\n[操作] 正在发送 '睡眠' 命令...")
    for attempt in range(retries):
        try:
            response = requests.post(f"{BASE_URL}/sleep", params={'level': 1})
            response.raise_for_status()
            print("✅ 命令发送成功！")
            time.sleep(1)
            check_cache_model_status()
            return
        except requests.exceptions.ConnectionError as e:
            print(f"❌ 连接被拒绝或服务器未启动: {e}，第{attempt+1}次重试")
        except requests.exceptions.RequestException as e:
            print(f"❌ '睡眠' 命令发送失败: {e}，第{attempt+1}次重试")
        time.sleep(delay)
    print("❌ 多次重试后仍然失败，请检查服务器状态。")

def wake_cache_model_up(retries: int = 3, delay: float = 2.0):
    """发送命令唤醒模型，失败时自动重试。"""
    print("\n[操作] 正在发送 '唤醒' 命令...")
    for attempt in range(retries):
        try:
            response = requests.post(f"{BASE_URL}/wake_up")
            response.raise_for_status()
            print("✅ 命令发送成功！模型正在重新加载到 GPU...")
            time.sleep(1)
            check_cache_model_status()
            return
        except requests.exceptions.ConnectionError as e:
            print(f"❌ 连接被拒绝或服务器未启动: {e}，第{attempt+1}次重试")
        except requests.exceptions.RequestException as e:
            print(f"❌ '唤醒' 命令发送失败: {e}，第{attempt+1}次重试")
        time.sleep(delay)
    print("❌ 多次重试后仍然失败，请检查服务器状态。")

class ChatOutput(BaseModel):
    token_ids: List[int]
    text: str

class ChatResponseItem(BaseModel):
    prompt_token_ids: List[int]
    outputs: List[ChatOutput]

class ChatResponse(BaseModel):
    responses: List[ChatResponseItem]

def dict_to_chat_response(data: Dict[str, Any]) -> ChatResponse:
    """
    Recursively convert a dictionary to a ChatResponse object
    """
    # First, convert all outputs to ChatOutput objects
    if "responses" in data:
        for i, response_item in enumerate(data["responses"]):
            if "outputs" in response_item:
                data["responses"][i]["outputs"] = [
                    ChatOutput(**output) for output in response_item["outputs"]
                ]
        
        # Then convert all response items to ChatResponseItem objects
        data["responses"] = [ChatResponseItem(**item) for item in data["responses"]]
    
    # Finally, convert the entire dict to a ChatResponse object
    return ChatResponse(**data)

class MultiTurnEnv(Environment):
    def __init__(self,
                 dataset: Dataset | None = None,
                 eval_dataset: Dataset | None = None,
                 system_prompt: str = "",
                 few_shot: List[Dict[str, str]] = [],
                 sampling_args: Dict[str, Any] = {},
                 mask_env_response: bool = True,
                 max_workers: int = 10,
                 max_steps: int = 10,
                 sleep_time: float = 1.0,
                 model_name: str = "",
                 **kwargs):
        super().__init__(**kwargs)
        self.system_prompt = system_prompt
        self.few_shot = few_shot
        if dataset is not None:
            self.dataset = format_dataset(
                dataset=dataset,
                system_prompt=self.system_prompt,
                few_shot=self.few_shot,
                model_name=model_name
            )
        else:
            self.dataset = None
        if eval_dataset is not None:
            self.eval_dataset = format_dataset(
                dataset=eval_dataset,
                system_prompt=self.system_prompt,
                few_shot=few_shot,
                model_name=model_name
            )
        else:   
            self.eval_dataset = None
        self.sampling_args = {
            "skip_special_tokens": False,
            "spaces_between_special_tokens": False,
            "n": 1
        }
        self.sampling_args.update(sampling_args)
        self.env_mask = 0 if mask_env_response else 1
        self.max_workers = max_workers
        self.sleep_time = sleep_time
        self.max_steps = max_steps
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.accelerator = Accelerator()
        self._inference_model = VLLMClient(
            host='localhost',
            server_port=8459,
        )

    def get_dataset(self, n: int = -1, seed: int = 0, **kwargs: Any) -> Dataset | None:
        if n > 0 and self.dataset is not None:
            return self.dataset.shuffle(seed=seed).select(range(n)) # type: ignore
        return self.dataset

    def get_eval_dataset(self, n: int = -1, seed: int = 0, **kwargs: Any) -> Dataset | None:
        if n > 0 and self.eval_dataset is not None:
            return self.eval_dataset.shuffle(seed=seed).select(range(n)) # type: ignore
        return self.eval_dataset

    @abstractmethod
    def is_completed(self, messages: List[Dict[str, str]], now_trun_text: str,**kwargs: Any) -> bool:
        pass

    @abstractmethod
    def env_response(self, messages: List[Dict[str, str]], now_trun_text: str, **kwargs: Any) -> Dict[str, str]:
        pass

    def step(self,
             states: List[Dict[str, Any]],
             llm: LLM | VLLMClient,
             sampling_params: SamplingParams) -> List[Dict[str, Any]]:
        
        live_indices = [i for i, s in enumerate(states) if not s["completed"]]
        messages_to_step = [states[i]["messages"] for i in live_indices]



        # breakpoint()
        # print("Waiting for everyone...(new verifiers)")
        # print(self.accelerator.process_index)
        # if self.accelerator.is_main_process:
        #     put_cache_model_to_sleep()
        #     # time.sleep(1)
        #     self._inference_model.wake_up()
        # print("Waiting for everyone...(new verifiers)")
        # self.accelerator.wait_for_everyone()

        if isinstance(llm, VLLMClient): 
            llm_responses = llm.chat(
                messages_to_step,
                n=1,
                repetition_penalty=sampling_params.repetition_penalty,
                temperature=sampling_params.temperature,
                top_p=sampling_params.top_p,
                top_k=sampling_params.top_k,
                min_p=sampling_params.min_p,
                max_tokens=sampling_params.max_tokens, # type: ignore
                stop=sampling_params.stop, # type: ignore
                include_stop_str_in_output=sampling_params.include_stop_str_in_output,
                skip_special_tokens=sampling_params.skip_special_tokens,
                spaces_between_special_tokens=sampling_params.spaces_between_special_tokens,
                add_generation_prompt =True,
                continue_final_message=False
            ) # type: ignore
            llm_responses = dict_to_chat_response(llm_responses).responses
        else:
            llm_responses = llm.chat(messages_to_step, sampling_params=sampling_params, use_tqdm=False) # type: ignore

        # self.accelerator.wait_for_everyone()
        # print("Waiting for everyone...(new verifiers)")
        # if self.accelerator.is_main_process:
        #     self._inference_model.sleep()
        #     time.sleep(1)
        #     wake_cache_model_up()
        # print("Waiting for everyone...(new verifiers)")
        # self.accelerator.wait_for_everyone()
        #for i, j in enumerate(live_indices):
        def update_state(j, llm_response):
            # sleep for 0-1 seconds to avoid rate limiting
            time.sleep(self.sleep_time * random.random())

            state = deepcopy(states[j])
            
            state["step_count"] += 1
            if len(state["prompt_ids"]) == 0:
                state["prompt_ids"] = llm_response.prompt_token_ids
            
            # if state["messages"][-1]['role'] != "assistant":
            #     state["messages"].append({"role": "assistant", "content": llm_response.outputs[0].text})
            # else :
            #     state["messages"][-1]['content'] += llm_response.outputs[0].text #TODO: 注释掉


            response_str = llm_response.outputs[0].text
            state["messages"].append({"role": "assistant", "content": response_str})
                
            state['now_turn_text'] = llm_response.outputs[0].text
        
            # get token lengths of env response and new completion
            total_prev_len = len(state["prompt_ids"]) + len(state["completion_ids"])
            # prompt_token_ids包含历史对话 + 上次的环境互动 - 上次的生成内容，就是上次的环境互动长度
            env_response_len  = len(list(llm_response.prompt_token_ids)) - total_prev_len # type: ignore
            new_completion_len = len(llm_response.outputs[0].token_ids)

            # update completion masks
            state["completion_mask"].extend([self.env_mask] * env_response_len)
            state["completion_mask"].extend([1] * new_completion_len)

            # update completion ids
            state["completion_ids"] = list(llm_response.prompt_token_ids) # type: ignore
            state["completion_ids"].extend(list(llm_response.outputs[0].token_ids))
            state["completion_ids"] = state["completion_ids"][len(state["prompt_ids"]):]

            if len(state['completion_ids']) > 1 and state["completion_ids"][-1] != 198 and state["completion_ids"][-2] != self.message_end_id: 
                state["completion_ids"].append(self.message_end_id)
                state["completion_ids"].append(198)
                state["completion_mask"].append(1)
                state["completion_mask"].append(1)

            if len(state["completion_ids"]) > len(state["completion_mask"]): # type: ignore
                state["completion_mask"].extend([1] * (len(state["completion_ids"]) - len(state["completion_mask"]))) # type: ignore
            if len(state["completion_mask"]) > len(state["completion_ids"]): # type: ignore
                state["completion_mask"] = state["completion_mask"][:len(state["completion_ids"])] # type: ignore

            if self.is_completed(state["messages"], state['now_turn_text']) or len(state["completion_ids"]) > 12288 - 1 or state["step_count"] > 15: # type: ignore
                state["completed"] = True
                state["completion_ids"] = state["completion_ids"][:sampling_params.max_tokens]
                state["completion_mask"] = state["completion_mask"][:len(state["completion_ids"])]
            else:
                state["messages"] = self.env_response(state["messages"], state['now_turn_text'])

            #还需要检查message是不是超出了max_tokens
            length = len(self.tokenizer.apply_chat_template(state['messages'], add_generation_prompt=False)) # type: ignore
            if length > 12288:
                state["completed"] = True
                state["completion_ids"] = state["completion_ids"][:sampling_params.max_tokens]
                state["completion_mask"] = state["completion_mask"][:len(state["completion_ids"])]

            # enforce that the completion mask and completion ids are the same length
            # weird bug that happens rarely and only for certain models; something tokenizer related :(
            if not len(state["completion_mask"]) == len(state["completion_ids"]):
                print(state["messages"])
                print(state["completion_mask"])
                print(state["completion_ids"])
                min_len = min(len(state["completion_mask"]), len(state["completion_ids"]))
                state["completion_mask"] = state["completion_mask"][:min_len]
                state["completion_ids"] = state["completion_ids"][:min_len]

            return j, state

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            results = list(executor.map(
                lambda args: update_state(*args),
                [(j, llm_responses[i]) for i, j in enumerate(live_indices)]
            ))

        for j, state in results:
            states[j] = state

        # self.accelerator.wait_for_everyone()
        # if self.accelerator.is_main_process:
        #     put_cache_model_to_sleep()
        #     # time.sleep(1)
        #     self._inference_model.wake_up()
        # self.accelerator.wait_for_everyone()

        return states

    def generate(self, prompts: List[List[Dict[str, Any]]],
                 llm: LLM | VLLMClient,  
                 sampling_params: SamplingParams,
                 **kwargs: Any) -> Dict[str, List[Sequence[int]] | List[str] |  List[List[Dict[str, Any]]]]:
        custom_sp = sampling_params.clone()
        for k, v in self.sampling_args.items():
            setattr(custom_sp, k, v)

        # initialize state variables
        all_completed = False
        states = [{
            "messages": m,
            "prompt_messages": len(m),
            "prompt_ids": [],
            "completed": False,
            "completion_ids": [],
            "completion_mask": [],
            "step_count": 0
        } for m in prompts]

        # main loop
        while not all_completed:
            states = self.step(states, llm, custom_sp)
            all_completed = all(state["completed"] for state in states)

        completion_messages = [s["messages"][s["prompt_messages"]:] for s in states]
        completion_ids = [s["completion_ids"] for s in states]
        completion_mask = [s["completion_mask"] for s in states]
        output = {
            "ids": completion_ids,
            "messages": completion_messages,
            "mask": completion_mask
        }
        return output

    def step_api(self, 
             client: Any,
             model: str,
             messages: List[Dict[str, str]],
             sampling_args: Dict[str, Any] = {},
             **kwargs: Any) -> Tuple[List[Dict[str, str]], bool]:
        """
        Execute a single step using OpenAI API, including environment response if needed.
        
        Args:
            client: OpenAI client instance
            messages: Conversation history
            model: Model name to use
            **kwargs: Additional arguments for the chat completion API
        
        Returns:
            Updated messages list with assistant response and possibly environment response
        """
        messages_copy = deepcopy(messages)
        
        try:            
            # Get assistant response
            response = client.chat.completions.create(
                model=model,
                messages=messages_copy,
                extra_body=sampling_args
            )
            
            # Add assistant response to messages
            assistant_msg = {
                "role": "assistant", 
                "content": response.choices[0].message.content
            }
            messages_copy.append(assistant_msg)
            
            # Check if we're done
            if self.is_completed(messages_copy):
                rollout_is_completed = True
            else:
                rollout_is_completed = False
                # If not done, get and add environment response
                env_msg = self.env_response(messages_copy)
                messages_copy.append(env_msg)
            
            return messages_copy, rollout_is_completed
            
        except Exception as e:
            # Handle errors by adding error message and returning
            error_msg = {"role": "assistant", "content": f"Error in API call: {str(e)}"}
            messages_copy.append(error_msg)
            return messages_copy, True
    
    def eval_api(self, 
                client: Any,
                model: str,
                max_concurrent: int = 32,
                timeout: int = 60,
                sampling_args: Dict[str, Any] = {},
                **kwargs: Any):
        
        eval_sampling_args = deepcopy(self.sampling_args)
        eval_sampling_args.update(sampling_args)
        """
        Evaluate model using OpenAI API with proper concurrency.
        
        Args:
            client: OpenAI client instance
            model: Model name as string
            max_concurrent: Maximum number of concurrent API calls
            timeout: Maximum seconds to wait for each example
            sampling_args: Arguments specific to sampling (separate from env sampling_args)
            **kwargs: Additional arguments for evaluation
        
        Returns:
            Tuple of (eval_dataset, rewards)
        """
        def run_evaluation():
            # Import libraries here to avoid requiring them for normal operation
            import asyncio
            from asyncio import Semaphore
            # Get the evaluation dataset
            if self.eval_dataset is None:
                self.eval_dataset = self.get_eval_dataset(**kwargs)
                
            if self.eval_dataset is None:
                raise ValueError("Failed to load evaluation dataset")
            
            eval_dataset = self.eval_dataset
            
            async def process_example(example, semaphore):
                async with semaphore:
                    # Initialize conversation with system prompt and few-shot examples
                    prompt = example["prompt"]
                    messages = deepcopy(example["prompt"])
                    answer = example["answer"]
                    
                    # Save the length of initial messages to extract just the interaction part later
                    initial_length = len(messages)

                    # Run the conversation loop until completion or max steps
                    for _ in range(self.max_steps):  # Safety limit on conversation turns
                        try:
                            # Run step_api to get model and environment response
                            # Note: step_api now returns a tuple (messages, is_completed)
                            step_result = await asyncio.get_event_loop().run_in_executor(
                                None,
                                lambda: self.step_api(
                                    client=client,
                                    model=model,
                                    messages=messages,
                                    sampling_args=eval_sampling_args
                                )
                            )
                            
                            # Unpack the step_api result
                            messages, is_completed = step_result
                            
                            # If the rollout is completed, break the loop
                            if is_completed:
                                break
                            
                        except Exception as e:
                            print(f"Error processing example {example.get('id', 'unknown')}: {str(e)}")
                            break
                    
                    # Extract only the interaction part (not system/few-shot)
                    completions = messages[initial_length:]
                    
                    return {
                        "prompt": prompt,
                        "completions": completions,
                        "task": example["task"],
                        "answer": answer
                    }
            
            async def run_all_examples():
                # Create semaphore for concurrency control
                from tqdm.asyncio import tqdm_asyncio

                semaphore = Semaphore(max_concurrent)
                
                # Process all examples concurrently
                tasks = [process_example(example, semaphore) for example in eval_dataset]
                results = await tqdm_asyncio.gather(
                    *tasks,
                    total=len(eval_dataset),
                    desc=f"Evaluating {len(eval_dataset)} examples"
                )
                
                return results
            
            # Run the async evaluation
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                results = loop.run_until_complete(run_all_examples())
            finally:
                loop.close()
            
            # Calculate rewards
            results_prompt = [result["prompt"] for result in results]
            results_answer = [result["answer"] for result in results]
            results_task = [result["task"] for result in results]
            results_completions = [result["completions"] for result in results]
            results = {"prompt": results_prompt, "answer": results_answer, "completions": results_completions, "task": results_task}
            
            reward_funcs = self.get_reward_funcs()
            rewards = {}
            
            for reward_func in reward_funcs:
                func_rewards = reward_func(**results) # type: ignore
                func_rewards = [fr for fr in func_rewards if fr is not None]
                func_reward_avg = sum(func_rewards) / max(1, len(func_rewards))
                func_name = reward_func.__name__ # type: ignore
                print(f"{func_name}: {func_reward_avg}")
                rewards[func_name] = func_reward_avg
            
            return rewards
            
        # Run the evaluation function
        return run_evaluation()
    

    