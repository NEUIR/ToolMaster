import json
import random
import os
import argparse

# 从ToolBench中选数据，不能在测试集中
def sample_data(all_train_data_path,test_data_path, output_path):
    with open(all_train_data_path,"r") as f:
        all_data = json.load(f)


    test_data = []
    files = os.listdir(test_data_path)
    for f in files:
        if f.endswith(".json"):
            with open(test_data_path + f,"r") as f:
                data = json.load(f)
                test_data += data

    print(len(all_data))
    print(len(test_data))

    # 获取test_data中的所有query_id
    test_query_ids = set([item for item in test_data])

    # 过滤all_data，排除query_id在test_data中的项
    filtered_data = [item for item in all_data if str(item['query_id']) not in test_query_ids]


    print("过滤后的数据量:", len(filtered_data))


    sampled_data = random.sample(filtered_data, 1000)

    print(f"采样后数据量: {len(sampled_data)}")


    with open(output_path, "w") as f:
        json.dump(sampled_data, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--all_train_data_path", type=str, default="ToolBench/data/instruction/G1_query.json", help="Path to the training data file.")
    parser.add_argument("--stabletoolbench_test_data_path", type=str, default="StableToolBench/solvable_queries/test_query_ids/", help="Path to the StableToolBench directory.")
    parser.add_argument("--output_path", type=str, default="data/for_sft/sampled_data/G1_sampled_data.json", help="Path to save the sampled data.")
    
    args = parser.parse_args()

    sample_data(args.all_train_data_path, args.stabletoolbench_test_data_path, args.output_path)
