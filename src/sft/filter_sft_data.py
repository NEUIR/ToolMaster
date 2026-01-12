import os,json,re
from openai import OpenAI
import argparse

def check_ans(message):

    answer_match = re.search(r"<answer>(.*?)</answer>", message[-1]['content'], re.DOTALL)
    answer = answer_match.group(1) if answer_match else ""
    if answer.strip() == "":
        return False
    return True

def check_format(message):
    
    if not isinstance(message, list):
        return False

    if not check_ans(message):
        return False
    
    for mes in message:
        if mes['role'] == 'assistant':
            mes['content'] = mes['content'].lstrip()
            think_match = re.search(r"<thought>(.*?)</thought>", mes['content'], re.DOTALL)
            if not think_match:
                # print(mes)
                # print("*"*40)
                return False
    
    for mes in message:
        if message.index(mes) == len(message) - 1:
            break
        if mes['role'] == 'assistant':
            tool_call_match = re.search(r"<｜tool calls begin｜>(.*?)<｜tool calls end｜>", mes['content'], re.DOTALL)
            if not tool_call_match:
                # print(mes)
                # print("*"*40)
                return False
    

    return True


def change_think(message):
    for mes in message:
        if mes['role'] == 'assistant':
            mes['content'] = mes['content'].replace('<thought>', '<think>').replace('</thought>', '</think>')
    return message

def change_tool_call(message):
    for mes in message:
        if mes['role'] == 'assistant':
            # 匹配 <｜tool calls begin｜> ... <｜tool calls end｜> 区块
            tool_pattern = re.compile(r'<｜tool calls begin｜>(.*?)<｜tool calls end｜>', re.DOTALL)
            match = tool_pattern.search(mes['content'])
            if match:
                tool_calls_content = match.group(1)
                # 匹配 <｜tool call begin｜>函数名<｜tool sep｜>{参数}<｜tool call end｜>
                call_pattern = re.compile(r'<｜tool call begin｜>(.*?)<｜tool sep｜>(.*?)<｜tool call end｜>', re.DOTALL)
                calls = call_pattern.findall(tool_calls_content)
                new_calls = []
                for func_name, args in calls:
                    # 构造新格式
                    new_call = f'<tool_call>{{"name": "{func_name.strip()}", "arguments": {args.strip()}}}</tool_call>'
                    new_calls.append(new_call)
                # 替换原有区块
                new_tool_calls_content = "\n".join(new_calls)
                mes['content'] = tool_pattern.sub(new_tool_calls_content, mes['content'])
    return message

def is_valid_tool_call(solution_message):
    """
    Check if the content within <tool></tool> tags in solution_str is valid JSON format
    and contains the necessary key-value pairs: tool_name and parameters
    
    Args:
        solution_message: String containing tool calls
    
    Returns:
        bool: Returns True if all tool call formats are correct, otherwise False
    """
    # breakpoint()
    # Extract content between <tool_call></tool_call> tags
    if len(solution_message) <= 1:
        return False

    for msg in solution_message:
        
        if msg['role'] != 'assistant' and solution_message.index(msg) != len(solution_message)-1:
            continue

        pattern = r'<tool_call>(.*?)</tool_call>'
        matches = re.findall(pattern, msg['content'], re.DOTALL)
        
        if not matches and solution_message.index(msg) != len(solution_message)-1:
            return False  # No tool call found
        
        # Check each tool call
        for content in matches:
            try:
                # 尝试解析JSON
                json_obj = json.loads(content.strip())
                
                # 检查是否是字典类型
                if not isinstance(json_obj, dict):
                    return False
                    
                # 检查是否包含必要的键值
                if "name" not in json_obj or "arguments" not in json_obj:
                    return False
                    
            except json.JSONDecodeError:
                # JSON解析失败
                return False
        
    # All tool calls meet the requirements
    return True

def check_format(solution_message):
    """
    Check if solution_message format is correct:
    1. solution_message[2] has one and only one <plan></plan> tag pair
    2. solution_message[-1] has one and only one <answer></answer> tag pair
    3. Each solution_message has at least one <think></think> tag pair
    4. Tags must appear in pairs and nesting is not allowed (<tool_call> must be followed by </tool_call>)

    Returns:
        bool: Returns True if format is correct, otherwise False
    """
    # breakpoint()
    if solution_message is None:
        return False
    
    # # Check required tag count
    # if solution_message[0]['content'].count("<plan>") != 1 or solution_message[0]['content'].count("</plan>") != 1:
    #     return False
    if solution_message[-1]['content'].count("<answer>") != 1 or solution_message[-1]['content'].count("</answer>") != 1:
        return False
    
    for msg in solution_message:
        if msg['role'] == 'assistant' and (msg['content'].count("<think>") < 1 or msg['content'].count("</think>") < 1):
            return False

    for msg in solution_message:
        if msg['role'] == 'assistant' and msg['content'].count("<tool_call>") != msg['content'].count("</tool_call>"):
            return False

    return True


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
    for api in sample_query['tool_doc']:
        # print(api.keys())   
        api_doc = {}
        api_doc['name'] = standardize(api['tool_name']) + "_" + standardize(api['api_name'])
        api_doc['description'] = api['api_description']
        api_doc['required_parameters'] = api['required_parameters']
        api_doc['optional_parameters'] = api['optional_parameters']
        api_doc['template_response'] = api['template_response'] if api.get('template_response') else None
        tool_doc.append(api_doc)

    # print(json.dumps(tool_doc, ensure_ascii=False, indent=4))
    print("Total {} APIs available for current query".format(len(tool_doc)))
    return tool_doc


def evaluate_trajectory_with_llm(conversation, client, model="gpt-4"):
    """
    Use LLM to evaluate if trajectory contains three key behaviors: global planning, tool exploration, validation and backtracking
    
    Args:
        conversation: Conversation history list
        client: OpenAI client
        model: Model name to use
    
    Returns:
        bool: True if passed evaluation, False if failed
    """
    
    evaluation_prompt = """You are an expert evaluator of AI Agent reasoning and tool usage. Your task is to analyze a conversation log between a User and an AI Assistant to determine if the Assistant exhibits a specific set of advanced problem-solving behaviors.

You must look for the presence of three distinct behaviors. The Assistant does not need to use exact keywords (like "Global Plan" or "Backtracking"), but the reasoning process in the <think> tags must clearly demonstrate these actions took place.

**The Three Required Behaviors:**

1. Global Planning & Decomposition:
   - The Assistant must set a high-level strategy at the beginning.
   - It should break complex user queries into smaller, manageable sub-goals or steps.
   - Criteria: Does the Assistant explicitly map out what it intends to do before jumping into tool calls?

2. Tool Exploration (Mandatory):
   - The Assistant must demonstrate an intent to "understand" or "test" a tool before fully relying on it for the final answer.
   - This can appear as:
     * Calling a tool to see its output format (schema exploration).
     * Calling a tool with sample data to verify behavior.
     * Explicitly stating in the thought process that a call is being made to "explore," "check capabilities," or "understand the response" (even if using real user data).
   - Criteria: Is there a step where the Agent tries to learn about the tool's behavior rather than just assuming it works perfectly immediately?

3. Validation & Backtracking (Self-Correction):
   - Validation: After receiving a tool output, the Assistant must evaluate if the data satisfy the user's request.
   - Resilience/Backtracking:
     * If an error occurs: The Assistant must acknowledge the error and propose a fix, a retry with different parameters, or a substitute tool.
     * If successful: The Assistant validates the data is correct. (Note: If the tool works perfectly, "backtracking" is not required, only validation is required).
   - Criteria: Does the Agent verify the results? If things go wrong, does it try to fix them instead of giving up or ignoring the error?

**Evaluation Rules:**
- Be Lenient on Format: Do not demand specific XML tags or numbered lists for the plan. Narrative paragraphs are acceptable if the logic is present.
- Contextual Exploration: "Exploration" is valid even if the agent uses the user's actual input, provided the intent described in the thought process is to verify how the tool functions or returns data.
- Partial Trajectories: If the log ends abruptly (e.g., during a retry), judge based on the behaviors exhibited so far. If the agent demonstrated the intent to fix an error, that counts as satisfying the Validation/Backtracking requirement.

**Output Format:**
Analysis: Briefly describe where you found evidence (or lack thereof) for each of the three behaviors.
Result: Output only "True" if ALL three behaviors are present. Output "False" if ANY of the three are missing.

**Conversation Log:**
{conversation}

Please provide your evaluation:"""
    
    # Build conversation string
    conversation_str = json.dumps(conversation, ensure_ascii=False, indent=2)
    
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": evaluation_prompt.format(conversation=conversation_str)}
            ],
            temperature=0.0
        )
        
        result_text = response.choices[0].message.content
        
        # Extract Result section
        if "Result:" in result_text:
            result_line = [line for line in result_text.split('\n') if 'Result:' in line][0]
            if 'True' in result_line:
                return True
            else:
                return False
        else:
            # If no explicit Result, try to judge from overall content
            return 'True' in result_text and 'False' not in result_text.split('Result')[-1] if 'Result' in result_text else False
            
    except Exception as e:
        print(f"LLM evaluation error: {e}")
        return False


def check_answer_status(query, conversation, client, model="gpt-4"):
    """
    Check answer status to determine if the answer adequately solves the query
    
    Args:
        query: User query
        conversation: Conversation history list
        client: OpenAI client
        model: Model name to use
    
    Returns:
        str: "Pass", "Fail", or "Unsure"
    """
    
    eval_prompt = """
<function>
<name>check_answer_status_and_steps</name>
<description>
Giving the query and the corresponding reasoning process of an answer, you need to:
1. Determine the `answer_status` of the answer by following these rules:
   - If you are confident that the answer is sufficient to determine whether the query is solved or not, return "Pass" or "Fail".
   - If the answer is not sufficient to determine whether the query is solved or not, for example, you need to check the complete reasoning process and API response information, return "Unsure".
   - If there are tool executions in the chain containing successful function calls, and those calls indeed solve the query, return "Pass".
   - If the API does not provide valid information and the model has tried all APIs to retrieve useful information, but none of the APIs provide any, return "Unsure".
   - If all API Observation messages indicate errors occurred, return "Fail".
   - If you find the information in the "final_answer" is not true/valid according to the messages in API Observation, return "Fail".
   - If you are unable to verify the authenticity and validity of the information or the information does not come from tool outputs, return "Unsure".


Output your thought in "content" and include `answer_status` in the JSON output.
The output format is:
```json
{{
    "content": "...",
    "answer_status": "..."
}}
```


---

Query:
{query}
Reasoning Process and Answer:
{answer}

</description>
</function>
"""
    
    # Build answer string
    answer_str = json.dumps(conversation, ensure_ascii=False, indent=2)
    
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": eval_prompt.format(query=query, answer=answer_str)}
            ],
            temperature=0.0
        )
        
        result_text = response.choices[0].message.content
        
        # Try to parse JSON
        try:
            # Extract JSON part
            json_match = re.search(r'```json\s*(.*?)\s*```', result_text, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
            else:
                # Try to parse entire text directly
                json_str = result_text
            
            result_json = json.loads(json_str)
            answer_status = result_json.get('answer_status', 'Unsure')
            return answer_status
        except json.JSONDecodeError:
            # If unable to parse JSON, try to extract from text
            if '"answer_status": "Pass"' in result_text or 'answer_status": "Pass"' in result_text:
                return "Pass"
            elif '"answer_status": "Fail"' in result_text or 'answer_status": "Fail"' in result_text:
                return "Fail"
            else:
                return "Unsure"
            
    except Exception as e:
        print(f"Answer status check error: {e}")
        return "Unsure"

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--api_key', type=str, required=True, help='API key for DeepSeek')
    parser.add_argument('--base_url', type=str, default='https://api.siliconflow.cn/v1/', help='Base URL for DeepSeek API')

    args = parser.parse_args()
    api_key = args.api_key
    base_url = args.base_url
    # Process all G1, G2, G3 files
    for group in ["G1", "G2", "G3"]:
        print(f"\n{'='*50}")
        print(f"Processing {group}_sampled_data.json")
        print(f"{'='*50}")
        
        # Filter data
        input_file = f"for_sft/sampled_data/{group}_sampled_data.json"
        with open(input_file) as f:
            data = json.load(f)
        data_ids = set()
        for item in data:
            data_ids.add(item['query_id'])
        len(data_ids)

        # Remove duplicates
        new_data = []
        seen_ids = set()
        for item in data:
            if item['query_id'] not in seen_ids:
                new_data.append(item)
                seen_ids.add(item['query_id'])

        len(new_data)
        data = new_data
        print("File count before filtering:",len(data))

        remove_ids = []
        for item in data[:]:
            message = item['message']
            if not check_format(message):
                remove_ids.append(data.index(item))

        data = [item for idx,item in enumerate(data) if idx not in remove_ids]

        # Filter data based on format
        for i in range(len(data)):
            data[i]['message'] = change_think(data[i]['message'])
            data[i]['message'] = change_tool_call(data[i]['message'])
            data[i]['message'] = data[i]['message'][2:]
            data[i]['message'][-1]['content'] = data[i]['message'][-1]['content'].replace("<｜tool calls end｜>", "")
        remove_ids = []
        for i in range(len(data)):
            if not check_format(data[i]['message']) or not is_valid_tool_call(data[i]['message']):
                remove_ids.append(i)

        print("File count before filtering:",len(data)) 
        print("File count after filtering:",len(data)-len(remove_ids))
        data = [item for idx,item in enumerate(data) if idx not in remove_ids]

        
        print("File count after filtering:",len(data))
        output_file = f"for_sft/format_filter_result/{group}_sampled_data.json"
        with open(output_file,"w") as f:
            json.dump(data, f, indent=4)
        print(f"{group} processing completed!")
        
    # Filter data based on prompt - Use LLM to evaluate trajectory quality
    print(f"\n{'='*50}")
    print("Starting LLM trajectory quality evaluation...")
    print(f"{'='*50}")
    
    # Initialize OpenAI client (need to configure API key and base_url)
    # Please modify these configurations according to actual situation
    client = OpenAI(
        api_key=api_key,
        base_url=base_url
    )
    model_name = 'deepseek-ai/DeepSeek-V3.1'
    
    # Read format-filtered data
    all_filtered_data = []
    for group in ["G1", "G2", "G3"]:
        input_file = f"for_sft/format_filter_result/{group}_sampled_data.json"
        if os.path.exists(input_file):
            with open(input_file) as f:
                data = json.load(f)
                all_filtered_data.extend(data)
    
    print(f"Total {len(all_filtered_data)} trajectories to evaluate")
    
    # Evaluate each trajectory using LLM
    quality_filtered_data = []
    for idx, item in enumerate(all_filtered_data):
        print(f"Evaluating {idx+1}/{len(all_filtered_data)}: query_id={item.get('query_id', 'unknown')}")
        
        # Evaluate trajectory
        passed = evaluate_trajectory_with_llm(item['message'], client, model_name)
        
        if passed:
            quality_filtered_data.append(item)
            print(f"  ✓ Passed evaluation")
        else:
            print(f"  ✗ Failed evaluation")
    
    print(f"\nFirst round evaluation completed!")
    print(f"Original count: {len(all_filtered_data)}")
    print(f"Passed count: {len(quality_filtered_data)}")
    print(f"Filter rate: {(1 - len(quality_filtered_data)/len(all_filtered_data))*100:.2f}%")
    
    # Save first round quality-filtered data
    with open("for_sft/quality_filtered_data_round1.json", "w") as f:
        json.dump(quality_filtered_data, f, indent=4, ensure_ascii=False)

    # Second round filtering - Check answer status
    print(f"\n{'='*50}")
    print("Starting second round filtering - Checking answer status...")
    print(f"{'='*50}")
    
    final_filtered_data = []
    answer_status_stats = {"Pass": 0, "Fail": 0, "Unsure": 0}
    
    for idx, item in enumerate(quality_filtered_data):
        print(f"Checking answer status {idx+1}/{len(quality_filtered_data)}: query_id={item.get('query_id', 'unknown')}")
        
        # Extract query
        query = item.get('query', '')
        
        # Check answer status
        answer_status = check_answer_status(query, item['message'], client, model_name)
        answer_status_stats[answer_status] = answer_status_stats.get(answer_status, 0) + 1
        
        if answer_status == "Pass":
            final_filtered_data.append(item)
            print(f"  ✓ Status: {answer_status} - Kept")
        else:
            print(f"  ✗ Status: {answer_status} - Filtered")
    
    print(f"\nSecond round evaluation completed!")
    print(f"First round passed count: {len(quality_filtered_data)}")
    print(f"Answer status statistics: {answer_status_stats}")
    print(f"Final kept count: {len(final_filtered_data)}")
    print(f"Overall filter rate: {(1 - len(final_filtered_data)/len(all_filtered_data))*100:.2f}%")
    
    # Save final filtered data
    with open("for_sft/quality_filtered_data.json", "w") as f:
        json.dump(final_filtered_data, f, indent=4, ensure_ascii=False)


    # Integrate data - Use quality-filtered data
    print(f"\n{'='*50}")
    print("Starting to integrate final training data...")
    print(f"{'='*50}")
    
    # Use quality-filtered data
    if os.path.exists("for_sft/quality_filtered_data.json"):
        with open("for_sft/quality_filtered_data.json") as f:
            example_train_data = json.load(f)
        example_train_data = {item['query_id']: item for item in example_train_data}
    else:
        # If no quality-filtered data exists, use format-filtered data
        print("Warning: Quality-filtered data not found, using format-filtered data")
        train_files = os.listdir("for_sft/format_filter_result")
        example_train_data = []
        for f in train_files:
            if f.endswith(".json"):
                with open("for_sft/format_filter_result/"+f,"r") as f:
                    data = json.load(f)
                    example_train_data += data
        example_train_data = {item['query_id']: item for item in example_train_data}

    system_prompt = """
You are a smart assistant capable of utilizing provided tools to answer users' questions. Follow this process to solve problems:

1. Create a global plan for the query.
2. Execute each step in the plan:
    * Record your thought process, formatted as `<think></think>`.
    * Call the appropriate tool by providing its name and parameters in JSON format, For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags: \n<tool_call>\n{{"name": <function-name>, "arguments": <args-json-object>}}\n</tool_call>
    * Get the result returned by the tool, formatted as `<tool_response></tool_response>`.
3. After completing all steps, provide the final answer, formatted as `<answer></answer>`.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{0}
</tools>
    """
    for key,item in example_train_data.items():
        # print(item.keys())
        item['instances'] = []
        item['instances'].append({"conversations": []})
        tool_doc_str = json.dumps(item['tool_doc'], ensure_ascii=False, indent=4)
        # item['instances'][0]['conversations'].append({"from": "system", "value": system_prompt.format(tool_doc_str)})
        item['instances'][0]['conversations'].append({"from": "system", "value": system_prompt.format(tool_doc_str)})
        item['instances'][0]['conversations'].append({"from": "user", "value": item['query']})
        # for conv in item['messages']:
        #     conv['value'] = conv.pop('content')
        item['instances'][0]['conversations'] += item['message']
    
    with open("for_sft/G123_train_data.json", "w") as f:
        json.dump(example_train_data, f, ensure_ascii=False, indent=2)
    
    print(f"\n{'='*50}")
    print(f"All processing completed! Final training data saved to for_sft/G123_train_data.json")
    print(f"Total {len(example_train_data)} training samples")
    print(f"{'='*50}")

    