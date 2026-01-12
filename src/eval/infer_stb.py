import re
import os
import json_repair,json
import copy
import requests
import argparse
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
from typing import List
from func_timeout import func_set_timeout
from vllm import LLM,SamplingParams
from transformers import AutoTokenizer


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

def get_tool_doc(sample_query):
    tools = sample_query['api_list']
    tools_doc = []
    for tool in tools:
        tool_doc = {}
        tool_doc['name'] = standardize(tool['tool_name']) + "_" + standardize(tool['api_name'])
        tool_doc['description'] = tool['api_description'] 
        tool_doc['required_parameters'] = tool['required_parameters']
        tool_doc['optional_parameters'] = tool['optional_parameters']
        tools_doc.append(tool_doc)

    return tools_doc


def call_tool(response_str:str,tools_doc: List[dict]):
    def calling_tool(tool_name,api_name,category, parameters :str):
        url = 'http://127.0.0.1:12006/virtual'
        toolbench_key = os.environ.get("TOOLBENCH_KEY", None)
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
    tool_pattern = re.compile(r'<tool_call>(.*?)</tool_call>', re.DOTALL)
    tool_content = tool_pattern.findall(response_str)
    decode_error = False
    for i,content in enumerate(tool_content):
        print(f"Calling tool {i+1}: {content}")
        if "<tool_call>" in content:
            print(response_str)
        try:
            tool_calling = json_repair.loads(content.strip())
        except BaseException:
            tool_calling = None
            decode_error = True
    
    if tool_calling is None or not isinstance(tool_calling,dict) or "name" not in tool_calling.keys() or "arguments" not in tool_calling.keys():
        decode_error = True
    
    have_tool = False
    if not decode_error:
        api_used = {
            "name": tool_calling["name"],
        }
        
        for tool in tools_doc:
            if tool_calling['name'] == standardize(tool['tool_name']) + "_" + standardize(tool['api_name']) :
                have_tool = True
                api_used = tool
                break
        #step 2 calling a tool and get the result 
    if decode_error:
        result = '{ "error": "Your tool calling format is wrong, please follow the format: <tool_call>{"name":"your_tool_name","arguments":"your_parameters(with json)"}</tool_call>" }'
    elif have_tool:
        result = calling_tool(
            tool_name=api_used['tool_name'],
            api_name=api_used['api_name'],
            category=api_used['category_name'],
            parameters=tool_calling['arguments']
        )
    else :
            print("no tool found, please check the tool name is correct")
            result = '{ "error": "no tool found, please check the tool name is correct" }'

    message = {"role": "tool", "content": result}

    if tool_calling is not None and not decode_error:
        tool_calling['arguments'] = json.dumps(tool_calling['arguments'], ensure_ascii=False) 

    return message,tool_calling if not decode_error else None
    # return result,tool_calling if not decode_error else None , content.lstrip()


def extract_responses(chat_responses) -> List[str]:
    """
    Extract text from batch chat responses (RequestOutput objects)
    """
    if isinstance(chat_responses, list):
        return [response.outputs[0].text for response in chat_responses]
    else:
        return [chat_responses.outputs[0].text]

def should_call_tool(response:str):
    """Check if the tool should be called based on the response string.
    """
    tool_pattern = re.compile(r'<tool_call>(.*?)</tool_call>', re.DOTALL)
    tool_content = tool_pattern.findall(response)
    return bool(tool_content)


def step(states, llm, sampling_params: SamplingParams):
    max_workers = 3
    live_indices = [i for i, state in enumerate(states) if not state['completed']]
    messages_to_step = [copy.deepcopy(states[i]["messages"]) for i in live_indices]


    llm_responses = llm.chat(
        messages_to_step,
        sampling_params=sampling_params,
        add_generation_prompt =True,
        continue_final_message=False
    ) 
    llm_responses = extract_responses(llm_responses)
    def update_state(j,llm_response:str):
        state = copy.deepcopy(states[j])
        state['step_count'] += 1
        # breakpoint()
        # if state["messages"][-1]['role'] != "assistant":
        #     state["messages"].append({"role": "assistant", "content": llm_response})
        # else :
        #     state["messages"][-1]['content'] += llm_response

        state["messages"].append({"role": "assistant", "content": llm_response})
        
        if not should_call_tool(llm_response) or state['step_count'] >= 20:
            state['completed'] = True
        else:
            result, tool_calling = call_tool(llm_response, state['api_list']) #FIXME： 修改参数适配
            if tool_calling is not None:
                # state['messages'][-1]['tool_calls'] = [{"function":tool_calling}]
                state['messages'].append(result)
            else: # FIXME: 如果tool调用格式错误，直接结束
                pass
        return j,state
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(
                lambda args: update_state(*args),
                [(j, llm_responses[i]) for i, j in enumerate(live_indices)]
            ))
    for j, state in results:
        states[j] = state
    return states




system_prompt = """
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
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--model_path", type=str, default="", help="Path to the model.")
    args = argument_parser.parse_args()

    model_path = args.model_path

    print(system_prompt)
    save_path = 'results/stb_results/'



    # debugpy.listen(("localhost", 9501))
    # print("Waiting for debugger attach...")
    # debugpy.wait_for_client()
    # print("Debugger attached.")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    llm = LLM(
        model = model_path,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.8,
    )


    sampling_params = SamplingParams(
        temperature = 0.1,
        stop=["</tool_call>"],
        include_stop_str_in_output=True,
        max_tokens=8192,
    )
    folder_path = 'data/stabletoolbench/solvable_queries/test_instruction'
    file_names = [f for f in os.listdir(folder_path) if f.endswith('.json')]


    test_datas={}
    for file in file_names:
        file_path = os.path.join(folder_path, file)
        with open(file_path, 'r', encoding='utf-8') as f:
            toolbench_data = json.load(f)

        if file not in test_datas.keys():
            test_datas[file] = []
        test_datas[file].extend(toolbench_data)

    
    batch_size = 16  
    length = 0  

    with tqdm(total=len(test_datas), ncols=40) as pbar:
        for key,test_data in test_datas.items():
            his_data = {}
            for batch_start in range(0, len(test_data), batch_size):
                batch = test_data[batch_start:batch_start + batch_size]
                length += len(batch)
                states =[
                    {"messages":  [{
                            "role": "system",
                            "content": system_prompt.format(json.dumps(get_tool_doc(sample),indent=4))
                        },
                        {
                            "role": "user",
                            "content": sample['query']
                        }],
                    "step_count": 0,
                    "completed": False,
                    "api_list" : list(sample['api_list'])
                    } for sample in batch
                ]
                for i, state in enumerate(states):
                    length = len(tokenizer.apply_chat_template(state["messages"]))
                    if length >= 32768:
                        states[i]['completed'] = True

                all_completed = False

                while not all_completed:
                    states = step(states,llm, sampling_params)
                    for state in states:
                        length = len(tokenizer.apply_chat_template(state["messages"]))
                        if length >= 32768:
                            state['completed'] = True

                    all_completed = all(state['completed'] for state in states)

                for i, state in enumerate(states):
                    his_data[test_data[i+batch_start]['query_id']] = {
                        "question": test_data[i+batch_start]['query'],
                        "query_id": test_data[i+batch_start]['query_id'],
                        "api_list": get_tool_doc(test_data[i+batch_start]),
                        "response": state['messages'],
                    }
                os.makedirs(save_path, exist_ok=True)
                json.dump(his_data, open(save_path+key, "w"), indent=4)
                pbar.update(len(batch))
