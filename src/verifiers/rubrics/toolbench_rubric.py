from typing import List, Dict
import json_repair

from verifiers.parsers import XMLParser
from verifiers.rubrics import Rubric
import re, json,os,debugpy
from vllm import LLM,SamplingParams
from accelerate import Accelerator
from verifiers.inference.vllm_client import VLLMClient
from openai import OpenAI
import concurrent.futures


eval_prompt ="""
<function>
<name>analyze_answer_and_verify_grounding</name>
<description>

Given a user query, the corresponding tool-calling trajectory (including tool returns), and the final answer, you must perform a dual task: first, conduct a detailed analysis of the reasoning and verification process, and second, determine a final status based on that analysis.

Your output must be **a single JSON object**.

**Part 1: Deep Logical and Verification Analysis (This will be the content of the `content` field in the JSON)**

You will act as a rigorous AI logic analyst. Your thought process must follow the guided questions below, culminating in a structured analytical report to be placed in the `content` field.

1.  **Tool Execution Analysis**: What tool calls were executed? For each call, what were the arguments and what information was returned in the corresponding observation? Summarize the key findings from all successful tool calls.
2.  **Query Resolution Analysis**: Based on the information gathered from the tool observations, was the user's original query fully addressed? Identify any aspects of the query that were successfully answered and any that were left unanswered.
3.  **Answer Provenance and Grounding**: How was the final answer constructed?
      * Trace each claim or piece of information in the final answer back to a specific tool observation. Is every statement in the answer directly supported and verifiable by the data returned from the tools?
      * Identify any information in the final answer that **cannot** be found in or is contradicted by the tool observations. This includes any inferences, assumptions, or "hallucinated" details.
4.  **Final Judgment**: Based on the analysis above, is the final answer a faithful and complete representation of the information gathered by the tools? Does it suffer from critical issues like being incomplete, or containing unverified/hallucinated information?

**Part 2: Final Status Determination (This will be the value of the `answer_status` field in the JSON)**

After completing the deep analysis in Part 1, your final status determination must consider **both the completeness of the answer and its verifiability against the tool outputs**. Adhere to the following strict rules to determine the `answer_status`:

  * `Fail`:
      * If all tool call observations indicate that errors occurred or all tool calls returned no results.
      * Or, if the information in the `final_answer` is proven to be false or is directly contradicted by the successful tool call observations.
      * Or, **if the `final_answer` contains significant information that is not supported by the tool call observations, making it un-verifiable and therefore unreliable.**
      * If the the `final_answer` includes the apologies or statements indicating inability to answer the query due to the tool's limitations.
  * `Unsure`:
      * If the tool calls were successful but failed to provide enough information to definitively answer the user's query.
      * Or, if the answer is too vague or incomplete to determine if the query has been resolved.
      * Or, if the answer is about the tool's own limitations rather than addressing the user's query.
  * `Pass`:
      * The tool calls successfully gathered the necessary information, and the `final_answer` is **fully supported by (grounded in)** the information returned by the tools, completely and accurately resolving the user's query.
**Output Format:**

```json
{{
  "content": "[Place your structured Markdown report from Part 1 here]",
  "answer_status": "[Place your final status from Part 2 here: 'Pass', 'Fail', or 'Unsure']"
}}
```

-----

Query:
{query}
Tool Trajectory and Final Answer:
{tool_trajectory_and_final_answer}

</description>
</function>
"""


import time


class ToolBenchRubricApi(Rubric):
    _judge_model = None
    _inference_model = None
    _initialized = False
    def __init__(self):

        token = os.environ.get("API_KEY", token)
        base_url = os.environ.get("BASE_URL", base_url)

        self.reward_funcs = [
            self.validate_format,
            self.validate_tool_calls,
            self.acc_reward_func,
        ]
        
        self.reward_weights = [
            1.0,
            1.0,
            1.0
        ]

        self._judge_model = OpenAI(api_key=token, base_url=base_url)
        self._model = 'deepseek-ai/DeepSeek-V3'

    def check_tool_available(self, solution_message):
        for msg in solution_message:
            if msg['role'] != 'tool':
                continue
            if msg['content'] == '{ "error": "no tool found, please check the tool name is correct" }':
                return False
        return True
        
        
    def is_valid_tool_call(self, solution_message):
        """
        判断solution_str中<tool></tool>标签内的内容是否是有效JSON格式
        并且包含tool_name和parameters这两个必要的键值
        
        Args:
            solution_message: 包含工具调用的字符串
        
        Returns:
            bool: 如果所有工具调用格式正确返回True，否则返回False
        """
        # breakpoint()
        # 提取<tool_call></tool_call>之间的内容
        if len(solution_message) <= 1:
            return False

        for msg in solution_message:
            
            if msg['role'] != 'assistant':
                continue

            pattern = r'<tool_call>(.*?)</tool_call>'
            matches = re.findall(pattern, msg['content'], re.DOTALL)
            
            if not matches and solution_message.index(msg) != len(solution_message)-1:
                return False  # 没有找到工具调用
            
            # 检查每个工具调用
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
            
        # 所有工具调用都符合要求
        return True
    
    def validate_tool_calls(self, completions: List[List[Dict[str, str]]], **kwargs) -> List[float]:

        return [0.5 if self.is_valid_tool_call(c) and self.check_tool_available(c) else 0 for c in completions]


    def check_format(self,solution_message):
        """
        检查solution_message的格式是否正确:
        1. solution_message[2]有且只有一个<plan></plan>标签对
        2. solution_message[-1]有且只有一个<answer></answer>标签对
        3. 每个solution_message中至少有一个<think></think>标签对
        4. 标签必须成对出现，且不允许嵌套（<tool_call>后必须是</tool_call>）

        Returns:
            bool: 如果格式正确返回True，否则返回False
        """
        # breakpoint()
        if solution_message is None:
            return False
        
        # # 检查必需标签数量
        # if solution_message[0]['content'].count("<plan>") != 1 or solution_message[0]['content'].count("</plan>") != 1:
        #     return False
        if solution_message[-1]['content'].count("<answer>") != 1 or solution_message[-1]['content'].count("</answer>") != 1:
            return False
        
        for msg in solution_message:
            if msg['role'] == 'assistant' and (msg['content'].count("<think>") != 1 or msg['content'].count("</think>") != 1):
                return False

        for msg in solution_message:
            if msg['role'] == 'assistant' and msg['content'].count("<tool_call>") != msg['content'].count("</tool_call>"):
                return False

        return True

    def validate_format(self, completions: List[List[Dict[str, str]]], **kwargs) -> List[float]:
        # def check_format(solution_message):
        #     """
        #     检查solution_message的格式是否正确:
        #     1. solution_message[2]有且只有一个<plan></plan>标签对
        #     2. solution_message[-1]有且只有一个<answer></answer>标签对
        #     3. 每个solution_message中至少有一个<think></think>标签对
        #     4. 标签必须成对出现，且不允许嵌套（<tool_call>后必须是</tool_call>）

        #     Returns:
        #         bool: 如果格式正确返回True，否则返回False
        #     """
        #     # breakpoint()
        #     if solution_message is None:
        #         return False
            
        #     # # 检查必需标签数量
        #     if solution_message[0]['content'].count("<plan>") != 1 or solution_message[0]['content'].count("</plan>") != 1:
        #         return False
        #     if solution_message[-1]['content'].count("<answer>") != 1 or solution_message[-1]['content'].count("</answer>") != 1:
        #         return False
            
        #     for msg in solution_message:
        #         if msg['role'] == 'assistant' and (msg['content'].count("<think>") < 1 or msg['content'].count("</think>") < 1):
        #             return False

        #     for msg in solution_message:
        #         if msg['role'] == 'assistant' and msg['content'].count("<tool_call>") != msg['content'].count("</tool_call>"):
        #             return False

        #     return True

        return [0.5 if self.check_format(c) else 0 for c in completions]
    
    def acc_reward_func(self, completions: List[List[Dict[str, str]]], answer, **kwargs) -> List[float]:
    
    
        """Reward function that checks if the answer is correct."""
        def check_answer(completion,question,try_times = 5) -> float:


            # questions = [c[1]['content'] for c in completions]

            # not to use the full completion but the tool call,tool response and final answer
            def get_tool_call_and_final_answer(messages):
                new_mes = []
                for message in messages:
                    if message['role'] == 'tool':
                        new_mes.append(message)
                    elif messages.index(message) == len(messages) - 1 and message['role'] == 'assistant':
                        new_mes.append(message)
                    elif message['role'] == 'assistant':
                        content = message['content']
                        tool_pattern = re.compile(r'<tool_call>(.*?)</tool_call>', re.DOTALL)        
                        tool_content = tool_pattern.findall(content)
                        if tool_content:
                            for tool in tool_content:
                                content = f"<tool_call>{tool}</tool_call>"
                                new_mes.append({"role":"assistant","content":content})

                return new_mes

            responses_detail = get_tool_call_and_final_answer(completion)

            # responses_ans = [extract_solution(c[-1]['content']) for c in completions]


            to_eval = [{"role": "user", "content": eval_prompt.format(query=question,tool_trajectory_and_final_answer=responses_detail)}]
            # 使用 chat 函数进行判断
            for i in range(try_times):
                try:
                    response = self._judge_model.chat.completions.create(
                        model=self._model,
                        messages=to_eval,
                        temperature=0.0,
                        max_tokens=2048,
                    )
                    result = response.choices[0].message.content
                    result = json_repair.loads(result)
                    break
                except Exception as e:
                    print(f"Error during get reward: {e}")
                    result = {'content': 'Error', 'answer_status': 'Unsure'}
                    time.sleep(2)
                    continue

            if isinstance(result, dict) and result.get('answer_status') == "Pass":
                return 1.0
            else:
                return 0.0
        


        # 先检查格式，只有格式通过的才并发检查答案，否则直接返回0分
        format_flags = [self.check_format(c) and self.is_valid_tool_call(c) and self.check_tool_available(c) for c in completions]
        # 记录每个需要检查答案的索引
        to_check_indices = [i for i, f in enumerate(format_flags) if f]
        to_check_data = [(completions[i], kwargs['question'][i]) for i in to_check_indices]
        # 并发检查格式通过的答案，结果按输入顺序返回
        answer_results = [0.0] * len(completions)
        if to_check_data:
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                futures = {executor.submit(check_answer, c, q): idx for (c, q), idx in zip(to_check_data, to_check_indices)}
                for future in concurrent.futures.as_completed(futures):
                    idx = futures[future]
                    try:
                        answer_results[idx] = future.result()
                    except Exception:
                        answer_results[idx] = 0.0
        # 格式不通过的直接为0.0
        for i, f in enumerate(format_flags):
            if not f:
                answer_results[i] = 0.0
        return answer_results
        

