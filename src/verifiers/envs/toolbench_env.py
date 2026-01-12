import subprocess
from typing import List, Dict, Any

from datasets import Dataset
import requests
import re,json
import os
import json_repair,time
from func_timeout import func_set_timeout

from accelerate import Accelerator

from verifiers.inference.vllm_client import VLLMClient
from verifiers.envs.multiturn_env import MultiTurnEnv
from verifiers.parsers import XMLParser
from verifiers.prompts import CODE_FEW_SHOT, CODE_PROMPT
from verifiers.rubrics import ToolBenchRubricApi
from verifiers import RewardFunc
from verifiers.utils import preprocess_dataset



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

def put_cache_model_to_sleep():
    """发送命令让模型进入睡眠模式。"""
    print("\n[操作] 正在发送 '睡眠' 命令...")
    try:
        response = requests.post(f"{BASE_URL}/sleep", params={'level': 1})
        response.raise_for_status()
        print("✅ 命令发送成功！")
        time.sleep(1) # 等待1秒让服务器处理
        check_cache_model_status()
    except requests.exceptions.RequestException as e:
        print(f"❌ '睡眠' 命令发送失败: {e}")

def wake_cache_model_up():
    """发送命令唤醒模型。"""
    print("\n[操作] 正在发送 '唤醒' 命令...")
    try:
        response = requests.post(f"{BASE_URL}/wake_up")
        response.raise_for_status()
        print("✅ 命令发送成功！模型正在重新加载到 GPU...")
        # 唤醒可能需要一些时间，这里等待几秒再检查状态
        time.sleep(3)
        check_cache_model_status()
    except requests.exceptions.RequestException as e:
        print(f"❌ '唤醒' 命令发送失败: {e}")

def standardize(string):
    res = re.compile("[^\\u4e00-\\u9fa5^a-z^A-Z^0-9^_]")
    string = res.sub("_", string)
    string = re.sub(r"(_)\1+","_", string).lower()
    while True:
        if len(string) == 0:
            return string
        if string[0] == "_":
            string = string[1:]
        else:
            break
    while True:
        if len(string) == 0:
            return string
        if string[-1] == "_":
            string = string[:-1]
        else:
            break
    if string[0].isdigit():
        string = "get_" + string
    return string

# For pipeline environment preparation

def get_white_list(tool_root_dir):
    # print(tool_root_dir)
    white_list_dir = os.path.join(tool_root_dir)
    white_list = {}
    for cate in os.listdir(white_list_dir):
        if not os.path.isdir(os.path.join(white_list_dir,cate)):
            continue
        for file in os.listdir(os.path.join(white_list_dir,cate)):
            if not file.endswith(".json"):
                continue
            standard_tool_name = file.split(".")[0]
            # print(standard_tool_name)
            with open(os.path.join(white_list_dir,cate,file)) as reader:
                js_data = json.load(reader)
            origin_tool_name = js_data["tool_name"]
            for api in js_data["api_list"]:
                api['tool_name'] = js_data["tool_name"]
                api['api_name'] = api['name']
                api['category'] = cate
                white_list[standardize(origin_tool_name)+"_"+standardize(api["name"])] = api
            # white_list[standardize(origin_tool_name)] = copy.deepcopy(js_data)
    return white_list



def get_all_tool():
    # pass
    tool_list = get_white_list('data/stabletoolbench/ToolEnv2404/tools')
    return tool_list

class ToolbenchEnv(MultiTurnEnv):
    def __init__(self,
                 dataset: Dataset | None = None,
                 eval_dataset: Dataset | None = None,
                 system_prompt: str = CODE_PROMPT,
                 few_shot: List[Dict[str, str]] = CODE_FEW_SHOT[0],
                 sampling_args: Dict[str, Any] = {
                     "stop": ["</tool_call>", "</answer>"],
                     "include_stop_str_in_output": True
                 },
                 mask_env_response: bool = True, 
                 max_steps: int = 5, 
                 model_name: str = "",
                 **kwargs):
        super().__init__(
            dataset=dataset,
            eval_dataset=eval_dataset,
            system_prompt=system_prompt,
            few_shot=few_shot,
            mask_env_response=mask_env_response,
            max_steps=max_steps,
            sampling_args=sampling_args,
            model_name=model_name,
            **kwargs
        )
        self.tool_list = get_all_tool()
        self.rubric = ToolBenchRubricApi()
        self.accelerator = Accelerator()
        self._inference_model = VLLMClient(
            host='localhost',
            server_port=8459,
        )
    
    def get_reward_funcs(self, **kwargs: Any) -> List[RewardFunc]:
        return self.rubric.get_reward_funcs()

    def get_reward_weights(self, **kwargs: Any) -> List[float]:
        return self.rubric.get_reward_weights()
    @func_set_timeout(30)
    def call_tool(self,response_str:str):
        """Call the tool and get the result.
        """
        def calling_tool(tool_name,api_name,category, parameters :str):
            url = 'http://127.0.0.1:12005/virtual'
            toolbench_key = os.getenv("TOOLBENCH_KEY", toolbench_key)
            data = {
                "category": category,
                "tool_name": tool_name,
                "api_name": api_name,
                "tool_input": parameters,
                "strip": "",
                "toolbench_key": toolbench_key,
            }
            headers = {
                'accept': 'application/json',
                'Content-Type': 'application/json',
            }

            # Make the POST request
            response = requests.post(url, headers=headers, data=json.dumps(data))
            print(response.text)
            result_str = response.text[:8096]
            return result_str
        
        #step 1 check if have a tool
        tool_pattern = re.compile(r'<tool_call>(.*?)</tool_call>', re.DOTALL)        
        tool_content = tool_pattern.findall(response_str)
        # Call the tool with the response string
        decode_error = False
        for i,content in enumerate(tool_content):
            print(f"Calling tool {i+1}: {content}")
            try:
                tool_calling = json_repair.loads(content.strip())
            except json.JSONDecodeError:
                tool_calling = None
                decode_error = True
        
        if tool_calling is None or not isinstance(tool_calling,dict) or "name" not in tool_calling.keys() or "arguments" not in tool_calling.keys():
            decode_error = True
        
        have_tool = False
        if not decode_error:
            api_used = {
                "tool_name": "None",
                "api_name": tool_calling["name"],
                "category_name": "None",
            }
            
            if tool_calling['name'] in self.tool_list.keys():
                have_tool = True 
                api_used = self.tool_list[tool_calling['name']]
        
        #step 2 calling a tool and get the result 
        if decode_error:
            result = '{ "error": "Your tool calling format is wrong, please follow the format: <tool_call>{"name":"your_tool_name","arguments":"your_parameters(with json)"}</tool_call>" }'
        elif have_tool:
            result = calling_tool(
                tool_name=api_used['tool_name'],
                api_name=api_used['api_name'],
                category=api_used['category'],
                parameters=tool_calling['arguments']
            )
        else :
                print("no tool found, please check the tool name is correct")
                result = '{ "error": "no tool found, please check the tool name is correct" }'

            

        result = {"role": "tool", "content": result}


        return result


    def is_completed(self, messages: List[Dict[str, str]], now_trun_text: str, **kwargs: Any) -> bool:
        #TODO: 
        #   1. 要处理最后的messages[-1] 判断是否已经结束
        #   就是判断最后一轮是否包含工具调用
        #   判断轮数是否超出了
        def should_call_tool(response:str):
            """Check if the tool should be called based on the response string.
            """
            tool_pattern = re.compile(r'<tool_call>(.*?)</tool_call>', re.DOTALL)
            tool_content = tool_pattern.findall(response)
            return bool(tool_content)
    
        return not should_call_tool(now_trun_text)


    def env_response(self, messages: List[Dict[str, str]], now_trun_text: str, **kwargs: Any) -> List[Dict[str, str]]:
        #TODO: 
        #   1. 要处理最后的messages[-1] 调用工具，并且返回结果加入到后面，然后完整返回（不需要多线程）

        # breakpoint()

        # self.accelerator.wait_for_everyone()
        # if self.accelerator.is_main_process:
        #     self._inference_model.sleep()
        #     time.sleep(5)
        #     wake_cache_model_up()
        # self.accelerator.wait_for_everyone()
        try:
            env_result = self.call_tool(now_trun_text)
        except BaseException as e:
            print("Tool call failed or timed out:", e)
            print("The tool call content is:")
            print(json.dumps(messages[-1], indent=4, ensure_ascii=False))
            print("***"*10)
            env_result = {"role": "tool", "content": '{ \"error\": \"Tool call failed or timed out\" }'}

        # self.accelerator.wait_for_everyone()
        # if self.accelerator.is_main_process:
        #     put_cache_model_to_sleep()
        #     time.sleep(5)
        #     self._inference_model.wake_up()
        
        # self.accelerator.wait_for_everyone()


        messages.append(env_result)
        # messages[-1]["content"] += result_str

        return messages
