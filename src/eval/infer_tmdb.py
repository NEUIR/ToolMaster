import re
import os
import json,json_repair
import copy
import requests
from concurrent.futures import ThreadPoolExecutor
from typing import List
from vllm import LLM,SamplingParams
from transformers import AutoTokenizer
import argparse

tool_doc_all = json.load(open("data/tmdb/tmdb_tool_doc.json", "r", encoding="utf-8"))
TMDB_API_KEY = os.getenv("TMDB_API_KEY", None)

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
    tool_doc = []
    
    for api in sample_query['api_list']:

        for tool in tool_doc_all:
            
            if api == tool['api_name'] :
                api_tmp = {}
                api_tmp['name'] = standardize(tool['api_name'])
                api_tmp['description'] = tool['api_description']
                api_tmp['required_parameters'] = tool['required_parameters']
                api_tmp['optional_parameters'] = tool['optional_parameters']
                # api_tmp['template_response'] = tool['template_response'] if tool.get('template_response') else None
                tool_doc.append(api_tmp)
                break

    # print(json.dumps(tool_doc, ensure_ascii=False, indent=4))
    print("总共有{}个API".format(len(tool_doc)))
    tool_doc = json.dumps(tool_doc, ensure_ascii=False, indent=2)
    return tool_doc


def call_tool(response_str:str,tool_doc: List, tokenizer=None):
    def calling_tool(url, parameters : dict, tokenizer=None):
        # parameters = parameters.strip()
        # parameters = json.loads(parameters) if parameters else {}
        text = ''
        if not isinstance(parameters, dict):
            text =  '{ "error": "Your parameters should be a json object, please check your parameters format" }'
        if '{' in url and '}' in url:
            params = re.findall(r'\{(.*?)\}', url)
            for param in params:
                if param in parameters:
                    url = url.replace(f'{{{param}}}', str(parameters[param]))
                    parameters.pop(param)
                else:
                    text = '{ "error": "Your parameters should contain all the required parameters" }'
        
        headers = {
            'accept': 'application/json',
            'Authorization' : f'Bearer {TMDB_API_KEY}',
        }

        # Make the GET request
        proxies = {
            "http": "http://127.127.2.1:11999",
            "https": "http://127.127.2.1:11999"
        }
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = requests.get(url, headers=headers, params=parameters, proxies=proxies)
                text = response.text
                break
            except Exception as e:
                print(f"requests.get error (attempt {attempt+1}): {e}")
                if attempt == max_retries - 1:
                    text = f'{{ "error": "requests.get failed after {max_retries} attempts: {e}" }}'
                else:
                    continue
        
        max_length = 2048
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if len(tokens) > max_length:
            tokens = tokens[:max_length]
            truncated_text = tokenizer.decode(tokens, skip_special_tokens=True)
            truncated_text += "\nResponse is too long and has been truncated and you need to use the other tools or change the arguments to get the useful information."
        else:
            truncated_text = text

        return truncated_text
    tool_pattern = re.compile(r'<tool_call>(.*?)</tool_call>', re.DOTALL)
    tool_content = tool_pattern.findall(response_str)
    decode_error = False
    for i,content in enumerate(tool_content):
        print(f"Calling tool {i+1}: {content}")
        try:
            tool_calling = json_repair.loads(content.strip())
        except BaseException as e:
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
        
        for tool in tool_doc_all:
            if standardize(tool['api_name']) == tool_calling['name']:
                have_tool = True
                api_used = tool
                break
        #step 2 calling a tool and get the result 
    if decode_error:
        result = '{ "error": "Your tool calling format is wrong, please follow the format: <tool_call>{"name":"your_tool_name","arguments":"your_arguments(with json)"}</tool_call>" }'
    elif have_tool:
        result = calling_tool(
            url=api_used['api_url'],
            parameters=tool_calling['arguments'],
            tokenizer=tokenizer
        )
    else:
        print("no tool found, please check the tool name is correct")
        result = '{ "error": "no tool found, please check the tool name is correct" }'

    

    result  = {"role":"tool", "content": result}

    return result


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


def step(states, llm, sampling_params: SamplingParams, tokenizer):
    max_workers = 3
    live_indices = [i for i, state in enumerate(states) if not state['completed']]
    messages_to_step = [states[i]["messages"] for i in live_indices]


    llm_responses = llm.chat(
        messages_to_step,
        sampling_params=sampling_params,
        add_generation_prompt =True,
        continue_final_message=False
    ) # type: ignore
    
    llm_responses = extract_responses(llm_responses)
    def update_state(j,llm_response:str):
        state = copy.deepcopy(states[j])
        state['step_count'] += 1

        state["messages"].append({"role": "assistant", "content": llm_response})
        
        
        if not should_call_tool(llm_response) or state['step_count'] >= 20:
            state['completed'] = True
        else:
            result = call_tool(llm_response, state['api_list'], tokenizer=tokenizer)#FIXME
            state["messages"].append(result)
        
               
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
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True, help='Path to the model')
    args = parser.parse_args()

    llm = LLM(
        model = args.model_path,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.9,
        skip_tokenizer_init=False,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    sampling_params = SamplingParams(
        stop=["</tool_call>"],
        include_stop_str_in_output=True,
        max_tokens=32768,
        temperature=0.1,
    )

    # for file_name in file_names:
    test_data={}

    with open("data/tmdb/tmdb.data.candidate=20.v2.json", "r", encoding="utf-8") as f:
        tmdb_data = json.load(f)
        if 'tmdb.json' not in test_data.keys():
            test_data['tmdb.json'] = []
        test_data['tmdb.json'].extend(tmdb_data)

    for key,item in test_data.items():
        print(item[0].keys())
        batch_size = 32  # 可以根据显存和需求调整
        length = 0  
        his_data = {}
        for batch_start in range(0, len(item), batch_size):
            batch = item[batch_start:batch_start + batch_size]
            length += len(batch)
            states =[
                {"messages":  [{
                        "role": "system",
                        "content": system_prompt.format(get_tool_doc(sample))
                    },
                    {
                        "role": "user",
                        "content": sample['query']
                    }],
                "step_count": 0,
                "completed": False,
                "api_list" : sample['api_list'] 
                } for sample in batch
            ]

            all_completed = False
            for state in states:
                max_model_len = 32768
                tokens = tokenizer.apply_chat_template(state["messages"], add_special_tokens=False)
                if len(tokens) > max_model_len:
                    states[states.index(state)]['completed'] = True
            while not all_completed:

                states = step(states,llm, sampling_params, tokenizer=tokenizer)
                for state in states:
                    max_model_len = 32768
                    tokens = tokenizer.apply_chat_template(state["messages"], add_special_tokens=False)
                    if len(tokens) > max_model_len:
                        states[states.index(state)]['completed'] = True
                all_completed = all(state['completed'] for state in states)


            for i, state in enumerate(states):
                his_data[item[i+batch_start]['qid']] = {
                    "question": item[i+batch_start]['query'],
                    "query_id": item[i+batch_start]['qid'],
                    "api_list": item[i+batch_start]['api_list'],
                    "response": state['messages'],
                }
            os.makedirs("results/tmdb/", exist_ok=True)
            json.dump(his_data, open("results/tmdb/tmdb_toolmaster.json", "w"), indent=4)

