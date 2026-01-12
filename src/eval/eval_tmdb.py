from openai import OpenAI
import json,json_repair
import os
import re
import argparse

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


api_key = os.getenv("API_KEY",None)
base_url = os.getenv("BASE_URL",None)



client = OpenAI(api_key=api_key, base_url=base_url)



def check_answer_status(query, answer):
    """
    Check the answer status for a given query and answer.
    
    Args:
        query (str): The query to evaluate.
        answer (str): The answer to evaluate.
    
    Returns:
        dict: A dictionary containing the content and answer status.
    """
    prompt = eval_prompt.format(query=query, answer=answer)

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=1024
        )
    except Exception as e:
        print(f"Error: {e}")
        return """{"content": "Error occurred", "answer_status": "Error"}"""
    result = response.choices[0].message.content
    return result



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--result_path', type=str, default='results/tmdb/', help='Path to save evaluation results')
    args = parser.parse_args()

    file_names = os.listdir(args.result_path)
    os.makedirs(os.path.join(args.result_path, "eval_results"), exist_ok=True)
    file_names = [f for f in file_names if f.endswith(".json")]

    print(file_names)

    for file_name in file_names:
        done = os.listdir(os.path.join(args.result_path, "eval_results"))
        done = [f for f in done if f.endswith(".json")]
        if file_name in done:
            print(f"File {file_name} already processed.")
            
            continue


        with open(os.path.join(args.result_path, file_name), "r") as f:
            data = json.load(f)
        results = []

        pass_num = 0
        for key,item in data.items():

            query = item["question"]
            message = item["response"]


            # Check answer status
            if message:
                status_result = check_answer_status(query, message)
                print(f"File: {file_name}, Query: {query[:50]}...")
                print(f"Status Result: {status_result}\n")
            else:
                status_result = "```json{content: 'No answer found', answer_status: 'Unsolved'}```"
            # Parse the status result
            status_re = re.search(r'```json(.*?)```', status_result if status_result is not None else "", re.DOTALL)
            status_result = status_re.group(1) if status_re else status_result
            # Convert the status result to JSON
            try:
                status_result = json_repair.loads(status_result)
            except BaseException or TypeError:
                # If JSON decoding fails, keep the original string
                status_result = status_result.strip()   
            if isinstance(status_result, dict) and status_result.get("answer_status") == "Pass":
                pass_num += 1
            print(f"Status Result: {status_result}\n")
            result = {
                "query": query,
                "query_id": item["query_id"],
                "response": message,
                "status_result": status_result
            }
            results.append(result)
        print(f"File: {file_name}, Pass Rate: {pass_num}/{len(data)} = {pass_num/len(data):.2f}")
        # Save the result to a new file
        path = os.path.join(args.result_path, "eval_results", "eval_tmdb_toolmaster.json")
        with open(path, "w") as f:
            json.dump(results, f, indent=4)
        print(f"Results saved to {path}")
