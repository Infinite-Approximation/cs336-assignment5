import os
import json

from typing import Callable, List

from vllm import LLM, SamplingParams

from cs336_alignment.utils import generate_prompts_using_r1_zero_prompt, evaluate_vllm
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn

def main():
    prompts, ground_truth = generate_prompts_using_r1_zero_prompt(split='validation')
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