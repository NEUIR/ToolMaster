import re
import os
import json_repair,json
import copy
import requests
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
from typing import List
from func_timeout import func_set_timeout
from vllm import LLM,SamplingParams
import argparse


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
    tools = sample_query['tools'].values()
    tools_doc = []
    for tool in tools:
        tool_doc = {}
        tool_doc['name'] = tool['name']
        tool_doc['description'] = tool['description']
        required_params = tool['parameters']['required']
        params = tool['parameters']['properties']
        update_params = {}
        for p in params.keys():
            update_params[p] = {}
            update_params[p]['name'] = p
            update_params[p]['type'] = params[p].get('type', 'string')
            update_params[p]['description'] = params[p].get('description', '')
            update_params[p]['enum'] = params[p].get('enum', [])

        
        tool_doc['required_parameters'] = [update_params[name] for name in required_params]
        tool_doc['optional_parameters'] = [update_params[name] for name in params.keys() if name not in required_params]
        tools_doc.append(tool_doc)
    
    return tools_doc

def get_feedback(tool_call, functions):
    @func_set_timeout(10)
    def excute_func(functions, func_name, func_args):
        for func in functions:
            if func.split('def')[1].split('(')[0].strip() == func_name:
                exec(func)
        return eval(func_name)(**func_args)

    res = ""

    try:
        tool_name = tool_call['tool_name']
        tool_args = tool_call['parameters']

        feedback = excute_func(functions, tool_name, tool_args)

        res =  json.dumps(feedback, ensure_ascii=False)
    except BaseException as e:
            res =  json.dumps(f"an error occured when call {tool_call['tool_name']}: {str(e)}",ensure_ascii=False)

    return res

def call_tool(response_str:str,tools_doc: List, functions: list):
    tool_pattern = re.compile(r'<tool_call>(.*?)</tool_call>', re.DOTALL)
    tool_content = tool_pattern.findall(response_str)
    decode_error = False
    for i,content in enumerate(tool_content):
        print(f"Calling tool {i+1}: {content}")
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
            if tool_calling['name'] == tool['name']:#TODO 这里需要修改
                have_tool = True
                api_used['name'] = tool['name']
                break
        #step 2 calling a tool and get the result 
    if decode_error:
        result = '{ "error": "Your tool calling format is wrong, please follow the format: <tool_call>{"name":"your_tool_name","arguments":"your_parameters(with json)"}</tool_call>" }'
    elif have_tool:
        result = get_feedback(tool_call={'tool_name': api_used['name'], 'parameters': tool_calling['arguments']}, functions=functions)
    else :
            print("no tool found, please check the tool name is correct")
            result = '{ "error": "no tool found, please check the tool name is correct" }'

    # result = '\n<result>'+result+'</result>'
    message = {"role": "tool", "content": result}
    # ai_message = {"role":"assistant", "content": content.lstrip(), "tool_calls": [tool_calling] if not decode_error else []}

    if tool_calling is not None and not decode_error:
        tool_calling['arguments'] = json.dumps(tool_calling['arguments'], ensure_ascii=False) ##FIXME json object must be string 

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
    llm_responses = llm.chat(#FIXME: 自动会更改的我messages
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
        pos = llm_response.find("<tool_call>")
        if pos == -1:
            pos = len(llm_response)
        state["messages"].append({"role": "assistant", "content": llm_response})
        
        if not should_call_tool(llm_response) or state['step_count'] >= 20:
            state['completed'] = True
        else:
            result, tool_calling = call_tool(llm_response, state['api_list'],state['functions'])
            # state["messages"][-1]['content'] += result_str
            if tool_calling is not None:
                # state['messages'][-1]['tool_calls'] = [{"function":tool_calling}]
                state['messages'].append(result)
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
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True, help='Path to the model checkpoint')
    args = parser.parse_args()

    llm = LLM(
        model = args.model_path,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.9,
    )

    sampling_params = SamplingParams(
        stop=["</tool_call>"],
        include_stop_str_in_output=True,
        max_tokens=8192,
        temperature=0.1
    )
    
    with open("data/toolhop/ToolHop.json") as f:
        test_data = json.load(f)


    batch_size = 128  
    length = 0  
    his_data = {}
    
    with tqdm(total=len(test_data), ncols=40) as pbar:
        for batch_start in range(0, len(test_data), batch_size):
            batch = test_data[batch_start:batch_start + batch_size]
            length += len(batch)
            states =[
                {"messages":  [{
                        "role": "system",
                        "content": system_prompt.format(get_tool_doc(sample))
                    },
                    {
                        "role": "user",
                        "content": sample['question']
                    }],
                "step_count": 0,
                "completed": False,
                "api_list" : list(sample['tools'].values()),
                "functions" : list(sample['functions'])
                } for sample in batch
            ]
            all_completed = False
            while not all_completed:
                states = step(states,llm, sampling_params)
                all_completed = all(state['completed'] for state in states)

            for i, state in enumerate(states):
                his_data[test_data[i+batch_start]['id']] = {
                    "question": test_data[i+batch_start]['question'],
                    "query_id": test_data[i+batch_start]['id'],
                    "api_list": get_tool_doc(test_data[i+batch_start]),
                    "response": state['messages'],
                    "ground_truth" : test_data[i+batch_start]['answer']
                }
            os.makedirs("results/toolhop", exist_ok=True)
            json.dump(his_data, open("results/toolhop/result_toolmaster.json", "w"), indent=4)
            pbar.update(len(batch))
