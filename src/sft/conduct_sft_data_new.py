import time
import json_repair
import openai
import json
import random
import os
import re
import copy
import requests
import argparse

from openai import OpenAI



model = "deepseek-ai/DeepSeek-V3.1"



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
            white_list[standardize(origin_tool_name)] = copy.deepcopy(js_data)
    return white_list

tool_list = get_white_list('data/stabletoolbench/ToolEnv2404/tools')


def get_tool_doc(sample_query):
    tool_doc = []
    for api in sample_query['api_list']:
        # print(api.keys())   
        api_doc = {}
        api_doc['api_name'] = standardize(api['tool_name']) + "_" + standardize(api['api_name'])
        api_doc['api_description'] = api['api_description']
        api_doc['required_parameters'] = api['required_parameters']
        api_doc['optional_parameters'] = api['optional_parameters']
        api_doc['template_response'] = api['template_response'] if api.get('template_response') else None
        tool_doc.append(api_doc)

    # print(json.dumps(tool_doc, ensure_ascii=False, indent=4))
    print("总共有{}个API".format(len(tool_doc)))
    return tool_doc



## 加入探索阶段
prompt = """
## Task Description

You are a smart assistant capable of utilizing provided tools to answer users' questions. Your primary strategy should be to use the available tools rather than relying on internal knowledge. Follow this enhanced process to solve problems, incorporating the behaviors of backtracking, setting sub - goals, validation, tool substitution, and exploration:

  1. **Create a global plan for the query**. This plan must include:
     * An exploration phase to understand tool functionality by making initial tool calls with sample inputs.
     * Decomposition of the task into sub - goals when necessary.

  2. **Execute each step in the plan**:
     * Record your thought process, formatted as `<thought></thought>`.
     * Call the appropriate tool by providing its name and parameters in JSON format, like `<｜tool calls begin｜><｜tool call begin｜>tool's name<｜tool sep｜>{{"parameters1": "value1", "parameters2": "value2"}}<｜tool call end｜><｜tool calls end｜>`, formatted as `<｜tool calls begin｜><｜tool call begin｜><｜tool call end｜><｜tool calls end｜>`.
     * Every turn must include one tool call and do not combine multiple tool calls in one turn.
     * Validate whether the result meets the requirements of the current step. If not, backtrack by revising the plan and repeating the relevant steps.
     * If a tool is unavailable or returns an error, consider using alternative tools that can achieve similar results, and adjust the plan accordingly.
     * Try your best to use the tools to obtain information and you can call the tools multiple times if necessary.

  3. **After completing all steps and validating the final result**, provide the final answer, formatted as `<answer></answer>`.

## Stopping Criteria

You can stop the problem - solving process when:

  * You have obtained a result that fully satisfies the user's request.
  * You have validated that the result meets all requirements.
  * All sub - goals have been successfully addressed.

## Tool Usage Policy

  * Always prioritize using the available tools to obtain information.
  * When uncertain about the accuracy or sufficiency of information from tools, perform additional tool calls or validation steps.
  * Do not use internal knowledge and only rely on tools to get information.
  * If a tool is unavailable, look for alternative tools within the provided documentation that can serve as substitutes to achieve the same objective.
  * Include an exploration phase in your plan to better understand tool behavior before applying them to the task. This phase is mandatory and must be completed before proceeding with the main task.

## Tool Documentation

Below is the documentation for available tools: {0}

## Example

<｜User｜>Tell me today's weather<｜end of sentence｜>
<｜Assistant｜><thought>
The user wants to know today's weather.
My plan is:
1.  **Explore**: First, I need to understand how the `weather_tool` works. I will make an exploratory call with a sample location, like "test_city", to see what kind of data it returns. This is a mandatory step.
2.  **Execute**: After understanding the tool, I'll determine the user's actual location.
3.  **Call Tool**: I will then call the `weather_tool` with the user's correct location.
4.  **Validate & Answer**: Finally, I will validate the result and present the weather information to the user in a clear format.

My plan is set. I will now execute the first step: the mandatory exploration call. I'll use 'test_city' as a sample location to check the tool's output format.</thought>
<｜tool calls begin｜><｜tool call begin｜>weather_tool<｜tool sep｜>{{"location": "test_city"}}<｜tool call end｜><｜tool calls end｜>**<｜end of sentence｜>**
<｜tool output begin｜>Returns sample weather data for test_city: {{"temperature": "15°C", "condition": "Cloudy", "humidity": "65%"}}<｜tool output end｜>
<｜Assistant｜><thought>
The exploration call was successful. The tool returns a JSON object with temperature, condition, and humidity. This is exactly the information needed to answer the user's query.
Now, I will proceed with the main task. The user did not specify a location, so I need to get their city and call the tool again.</thought>
｜tool calls begin｜><｜tool call begin｜>weather_tool<｜tool sep｜>{{"location": "user's city"}}<｜tool call end｜><｜tool calls end｜>**<｜end of sentence｜>**
<｜tool output begin｜>Returns the weather info for the user's city: {{"temperature": "22°C", "condition": "Sunny", "humidity": "50%"}}<｜tool output end｜>
<｜Assistant｜><thought>
I have successfully retrieved the weather information for the user's city. The data is valid and complete. Now I will format this information into a final, user-friendly answer.</think>
<answer>Today's weather in ${{user's city}} is as follows: ${{weather info details}}</answer>
<｜end of sentence｜>


Follow this process to answer users' questions, making sure to incorporate backtracking, setting sub - goals, validation, tool substitution, and exploration as needed, prioritize tool usage, and stop when the problem - solving criteria are met. The exploration phase is mandatory and must be included in your plan.
"""


def calling_tool(tool_name,api_name,category, parameters :str, toolbench_key=''):
    url = 'http://127.0.0.1:12005/virtual'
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
    return response.text

def calling_tool_deepseek(api_key, message, sample_query, toolbench_key='', client=None):
    # Please install OpenAI SDK first: `pip3 install openai`


    tool_pattern = re.compile(r'<｜tool call begin｜>(.*?)<｜tool call end｜>', re.DOTALL)

    step = 1
    while True:
        print("第 {0} 次请求".format(step))
        for try_times in range(10):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=message,
                    stream=False,
                    stop=['<｜tool calls end｜>']
                )
                print(response.choices[0].message.content)
                if response.choices[0].message.content.strip() == "":
                    print("返回为空，等待6秒后重试")
                    time.sleep(6)
                    continue
                break
            except Exception as e:
                print(f"请求失败: {e}")
                time.sleep(6)
                continue
        
        response_str = response.choices[0].message.content
        if response.choices[0].finish_reason == "stop":
            response_str += "<｜tool calls end｜>"
        
         # 提取tool调用内容

        tool_content = tool_pattern.findall(response_str)

        if "<answer>" in response_str or len(tool_content) < 1 :
            message.append(
                {"role":"assistant","content":response_str})
            
            print("已经完成了所有的tool调用")
            break
    
        tool_calling = {}

        print(f"找到 {len(tool_content)} 个tool标签内容:")
        for i, content in enumerate(tool_content, 1):
            print(f"\n--- Tool {i} ---")
            print(content.strip())
            tool_name = content.strip().split('<｜tool sep｜>')[0]
            parameters = content.strip().split('<｜tool sep｜>')[1]
            tool_calling["name"] = tool_name
            tool_calling["arguments"] = json_repair.loads(parameters) 
        print(tool_calling)

        # 处理工具调用
        api_used = {
            "tool_name": "None",
            "api_name": tool_calling["name"],
            "category_name": "None",
        }
        have_tool = False
        for tool in sample_query['api_list']:
            if standardize(tool['tool_name']) + "_" + standardize(tool['api_name']) == tool_calling['name']:
                api_used = tool
                have_tool = True
                break


        if have_tool:
            result = calling_tool(
            tool_name=api_used['tool_name'],
            api_name=api_used['api_name'],
            category=api_used['category_name'],
            parameters=tool_calling['arguments'],
            toolbench_key=toolbench_key
            )
        else :
            print("没有找到工具")
            result = "not find the tool please check the tool name"
            print(message[0]['content'])
            print(message[-1]['content'])
            

        message.append(
            {"role":"assistant","content":response_str}
        )

        message.append(
            {"role":"tool","content":result,"tool_call_id": tool_calling['name']}
        )
        step+=1
        print("="*20)

    return message


import concurrent.futures
import threading
from tqdm import tqdm

def process_single_query(sample_query, prompt_template, api_key, toolbench_key='', client=None):
    """处理单个查询样本"""
    try:
        tool_doc = get_tool_doc(sample_query)
        tool_doc_str = json.dumps(tool_doc, ensure_ascii=False, indent=4)
        message = [
            {"role": "system", "content": prompt_template.format(tool_doc_str)},
            {"role": "user", "content": "" + sample_query['query'] + "\n\n"},
        ]
        
        message = calling_tool_deepseek(api_key, message, sample_query, toolbench_key=toolbench_key, client=client)
        
        return {
            "query": sample_query['query'],
            "query_id": sample_query['query_id'],
            "tool_doc": tool_doc,
            "message": message
        }
    except Exception as e:
        print(f"处理查询 {sample_query.get('query_id', '未知ID')} 时出错: {str(e)}")
        return None
    
def process_batch_file(file_path, prompt_template, prompt_name, api_key, save_file_path,batch_size=5, max_workers=5, toolbench_key='', client=None):
    """批量多线程处理文件"""
    print(f"开始处理文件: {file_path}")
    all_data = []
    print_lock = threading.Lock()
    result_lock = threading.Lock()
    
    # 读取已完成的数据
    output_file_path = os.path.join(save_file_path, f"{prompt_name}_{os.path.basename(file_path)}")
    os.makedirs(save_file_path, exist_ok=True)
    if os.path.exists(output_file_path):
        print(f"检测到已存在的输出文件，加载已完成的数据: {output_file_path}")
        with open(output_file_path, 'r', encoding='utf-8') as output_file:
            all_data = json.load(output_file)
        print(f"已加载 {len(all_data)} 条已完成的数据")
        return all_data
    else:
        print("没有找到已存在的输出文件，将从头开始处理")

    # 读取数据
    with open(file_path, 'r', encoding='utf-8') as f:
        toolbench_data = json.load(f)

    finished_ids = []
    # 过滤已经处理过的数据
    for item in toolbench_data:
        if "message" in item.keys():
            finished_ids.append(item['query_id'])
    print(f"已经处理过 {len(finished_ids)} 条数据，跳过这些数据")
    toolbench_data = [item for item in toolbench_data if item['query_id'] not in finished_ids]
    
    total_queries = len(toolbench_data)
    print(f"共有 {total_queries} 条查询需要处理")
    
    
    # 按批次处理数据
    for batch_start in range(0, total_queries, batch_size):
        batch_end = min(batch_start + batch_size, total_queries)
        current_batch = toolbench_data[batch_start:batch_end]
        batch_results = []
        
        print(f"处理批次 {batch_start//batch_size + 1}/{(total_queries + batch_size - 1)//batch_size} ({batch_start+1}-{batch_end})")
        
        batch_output_path = os.path.join(save_file_path, f"{prompt_name}_{os.path.basename(file_path)}_batch_{batch_start//batch_size + 1}")
        # 断点续接：如果该 batch 已经处理过，直接加载
        if os.path.exists(batch_output_path):
            print(f"检测到已存在的批次文件，跳过处理，直接加载: {batch_output_path}")
            with open(batch_output_path, 'r', encoding='utf-8') as output_file:
                loaded_batch = json.load(output_file)
                batch_results.extend(loaded_batch)
            with result_lock:
                all_data.extend(batch_results)
            continue

        # 使用线程池并行处理批次中的查询
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_query = {executor.submit(process_single_query, query, prompt_template, api_key, toolbench_key=toolbench_key, client=client): query for query in current_batch}
            
            for future in tqdm(concurrent.futures.as_completed(future_to_query), total=len(future_to_query), desc="处理进度"):
                query = future_to_query[future]
                try:
                    result = future.result()
                    if result:
                        with result_lock:
                            batch_results.append(result)
                except Exception as e:
                    with print_lock:
                        print(f"处理查询 {query.get('query_id', '未知ID')} 时发生异常: {str(e)}")
        
        # 合并批次结果
        with result_lock:
            all_data.extend(batch_results)
        
        # 每批次完成后保存一次，避免全部丢失
        os.makedirs(save_file_path, exist_ok=True)
        batch_output_path = os.path.join(save_file_path, f"{prompt_name}_{os.path.basename(file_path)}_batch_{batch_start//batch_size + 1}")
        with open(batch_output_path, 'w', encoding='utf-8') as output_file:
            json.dump(batch_results, output_file, ensure_ascii=False, indent=4)
        print(f"批次 {batch_start//batch_size + 1} 数据已保存到 {batch_output_path}")
    
    # 保存完整结果
    output_file_path = os.path.join(save_file_path, f"{prompt_name}_{os.path.basename(file_path)}")
    os.makedirs(save_file_path, exist_ok=True)
    with open(output_file_path, 'w', encoding='utf-8') as output_file:
        json.dump(all_data, output_file, ensure_ascii=False, indent=4)
    
    print(f"所有数据已保存到 {output_file_path}")
    return all_data

def process_all_files(folder_path, prompt_dict, api_key, save_file_path ,batch_size=5, max_workers=5, toolbench_key='', client=None):
    """处理所有文件，支持多种提示模板"""
    # 获取文件夹中的所有文件名
    file_names = [f for f in os.listdir(folder_path) if f.endswith('.json')]
    print(f"找到 {len(file_names)} 个JSON文件")
    
    for prompt_template, prompt_name in prompt_dict.items():
        print(f"\n使用提示模板: {prompt_name}")
        
        for file_name in file_names:

            file_path = os.path.join(folder_path, file_name)
            process_batch_file(
                save_file_path=save_file_path,
                file_path=file_path,
                prompt_template=prompt_template,
                prompt_name=prompt_name,
                api_key=api_key,
                batch_size=batch_size,
                max_workers=max_workers,
                toolbench_key=toolbench_key,
                client=client
            )
            print("="*50)



if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--api_key', type=str, required=True, help='API key for DeepSeek')
    parser.add_argument('--base_url', type=str, default='https://api.siliconflow.cn/v1/', help='Base URL for DeepSeek API')
    parser.add_argument('--tool_root_dir', type=str, default='toolenv2404_filtered/', help='Path to the tool root directory')
    parser.add_argument('--toolbench_key', type=str, default='', help='ToolBench API key')
    args = parser.parse_args()
    api_key = args.api_key
    base_url = args.base_url
    toolbench_key = args.toolbench_key


    client = OpenAI(api_key=api_key, base_url=base_url)
    # 可配置的参数
    batch_size = 100  # 每批处理的查询数
    max_workers = 20  # 每批使用的最大线程数


    save_file_path = "data/for_sft/conduct_data"
    prompt_file_name = {
        prompt: "prompt",
    }

    process_all_files(
        folder_path='data/for_sft/sampled_data',
        save_file_path=save_file_path,
        prompt_dict=prompt_file_name,
        api_key=api_key,
        batch_size=batch_size,
        max_workers=max_workers,
        toolbench_key=toolbench_key,
        client=client
    )