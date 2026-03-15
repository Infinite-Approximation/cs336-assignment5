import os
import json

from typing import Callable, List

from vllm import LLM, SamplingParams

from cs336_alignment.math_baseline.data_load import load_math_problems
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn

def evaluate_vllm(
    vllm_model: LLM,
    reward_fn: Callable[[str, str], dict[str, float]],
    prompts: List[str],
    ground_truth: List[str],
    eval_sampling_params: SamplingParams
) -> None:
    """
    Evaluate a language model on a list of prompts,
    compute evaluation metrics, and serialize results to disk.
    """
    outputs = vllm_model.generate(prompts=prompts, sampling_params=eval_sampling_params, use_tqdm=True)
    
    output_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'infer.jsonl')
    with open(output_file, 'w') as f:
        for i, output in enumerate(outputs):
            response_text = output.outputs[0].text
            metrics = reward_fn(response_text, ground_truth[i])
            result = {
                'prompts': prompts[i],
                'generation': response_text,
                'metrics': metrics
            }
            f.write(json.dumps(result) + '\n')


def generate_prompts_using_r1_zero_prompt():
    problems = load_math_problems(split='validation', data_dir='data/MATH')
    r1_zero_prompt_template = "A conversation between User and Assistant. The User asks a question, and the Assistant solves it. The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. The reasoning process is enclosed within <think> </think> and answer is enclosed within <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\nUser: {question}\nAssistant: <think>"
    prompts = []
    ground_truth = []
    for problem in problems:
        r1_zero_prompt = r1_zero_prompt_template.format(question=problem['problem'])
        prompts.append(r1_zero_prompt)
        ground_truth.append(problem['answer'])
    return prompts, ground_truth

def main():
    prompts, ground_truth = generate_prompts_using_r1_zero_prompt()
    # 构造采样参数
    sampling_params = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=1024)
    sampling_params.stop = ["</answer>"]
    sampling_params.include_stop_str_in_output = True
    # 创建模型
    vllm_model = LLM(model="Qwen/Qwen2.5-Math-1.5B")
    # 进行推理
    evaluate_vllm(vllm_model=vllm_model, 
                  reward_fn=r1_zero_reward_fn,
                #   prompts=prompts[:10], # 先只测试前10条,
                  prompts=prompts,
                  ground_truth=ground_truth,
                  eval_sampling_params=sampling_params)

if __name__ == '__main__':
    main()