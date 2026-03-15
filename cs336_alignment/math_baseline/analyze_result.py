import json
import os

def load_infer_res():
    infer_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'infer.jsonl')
    results = []
    with open(infer_file, 'r') as f:
        for line in f:
            result = json.loads(line)
            results.append(result)
    print(f"Total results loaded: {len(results)}")
    return results

def main():
    results = load_infer_res()
    num_format_1_answer_1, num_format_1_answer_0, num_format_0_answer_0 = 0, 0, 0
    format_1_answer_0_responses = []
    format_0_answer_0_responses = []
    for result in results:
        metrics = result['metrics']
        if metrics['format_reward'] == 1.0 and metrics['answer_reward'] == 1.0:
            num_format_1_answer_1 += 1
        elif metrics['format_reward'] == 1.0 and metrics['answer_reward'] == 0.0:
            num_format_1_answer_0 += 1
            format_1_answer_0_responses.append(result['generation'])
        elif metrics['format_reward'] == 0.0 and metrics['answer_reward'] == 0.0:
            num_format_0_answer_0 += 1
            format_0_answer_0_responses.append(result['generation'])

    print(f"Number of samples with format_reward=1.0 and answer_reward=1.0: {num_format_1_answer_1}")
    print(f"Number of samples with format_reward=1.0 and answer_reward=0.0: {num_format_1_answer_0}")
    print(f"Number of samples with format_reward=0.0 and answer_reward=0.0: {num_format_0_answer_0}")

    # 打印一些format_reward=0.0和answer_reward=0.0的例子，看看模型在格式错误且答案错误时的输出是什么样子的
    print("\nExamples with format_reward=0.0 and answer_reward=0.0:")
    for i, response in enumerate(format_0_answer_0_responses[:10]):
        print(f"Example {i+1}:\n{response}\n")
    
    print("=" * 50)

    # 打印一些format_reward=1.0但answer_reward=0.0的例子，看看模型在格式正确但答案错误时的输出是什么样子的
    print("\nExamples with format_reward=1.0 and answer_reward=0.0:")
    for i, response in enumerate(format_1_answer_0_responses[:10]):
        print(f"Example {i+1}:\n{response}\n")

if __name__ == '__main__':
    main()