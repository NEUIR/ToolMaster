import json,argparse


def get_result_em(path):
    with open(path,'r') as f:
        samples = json.load(f)
    correct_num = 0
    for key in samples.keys():
        sample=samples[key]
        samples[key]['answers_correct'] = False
        if sample['response'][-1]['role'] == 'assistant' and sample['response'][-1]['content']:
            ground_truth_str = sample['ground_truth']
            solution_str = sample['response'][-1]['content']
            if '<answer>' in solution_str:
                solution_str = solution_str.split('<answer>')[-1]
                if '</answer>' in solution_str:
                    solution_str = solution_str.split('</answer>')[0]
            try:
                ground_truth = eval(ground_truth_str.strip())
            except Exception:
                if str(ground_truth_str).removesuffix('.0').lower() in str(solution_str).removesuffix('.0').replace(',', '').lower():
                    samples[key]['answers_correct'] = 1

            else:
                try:
                    solution = eval(solution_str.strip())
                except Exception:
                    pass
                else:
                    if ground_truth == solution:
                        samples[key]['answers_correct'] = 1

            
            if samples[key]['response'][-2]['role'] == 'tool' and samples[key]['ground_truth'].removesuffix('.0').lower() in samples[key]['response'][-2]['content'].removesuffix('.0').replace(',', '').lower():
                samples[key]['answers_correct'] = 1
        if samples[key]['answers_correct']:
            correct_num += 1

        # samples[key]['answers_correct'] = success
    print(len(samples))
    json.dump(samples, open(path + '_eval_result.json', 'w'), indent=4)
    print(correct_num)
    return correct_num / len(samples)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--result_path', type=str, required=True, help='Path to the result json file')
    args = parser.parse_args()

    em = get_result_em(args.result_path)
    print(f'EM: {em:.4f}')