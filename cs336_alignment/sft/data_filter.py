import json
from typing import Callable

from git import List
from vllm import LLM, SamplingParams

from cs336_alignment.sft.vllm_startup import init_vllm
from cs336_alignment.utils import load_sft_data
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn

def filter_wrong_data(
    vllm_model: LLM,
    reward_fn: Callable[[str, str], dict[str, float]],
    prompts: List[str],
    ground_truth: List[str],
    eval_sampling_params: SamplingParams,
    save_path: str = "data/MATH/train_filtered.jsonl"
):
    outputs = vllm_model.generate(prompts=prompts, sampling_params=eval_sampling_params, use_tqdm=True)
    results = []
    for i, output in enumerate(outputs):
        response_text = output.outputs[0].text
        metrics = reward_fn(response_text, ground_truth[i])
        if metrics['reward'] == 1.0:
            result = {
                "input": prompts[i],
                "output": ground_truth[i],
            }
            results.append(result)
    print(f"Filtered {len(results)}/{len(prompts)} examples that are correct according to the reward function.")
    # 可以将 results 保存到文件中，供后续使用
    with open(save_path, 'w') as f:
        for item in results:
            f.write(json.dumps(item) + '\n')
    print(f"Saved filtered data to {save_path}")

def main():
    sft_data = load_sft_data()
    prompts = [item['input'] for item in sft_data]
    ground_truth = [item['output'] for item in sft_data]
    # 构造采样参数
    sampling_params = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=1024)
    sampling_params.stop = ["</answer>"]
    sampling_params.include_stop_str_in_output = True
    # 创建模型
    ckpt_dir = "cs336_alignment/sft/checkpoint/num_entries_5832.pt"  # 这是目录
    llm = init_vllm(
        model_id=ckpt_dir,
        device="cuda:0",
        seed=42,
        gpu_memory_utilization=0.65,
    )
    filter_wrong_data(
        vllm_model=llm,
        reward_fn=r1_zero_reward_fn,
        prompts=prompts,
        ground_truth=ground_truth,
        eval_sampling_params=sampling_params,
    )


if __name__ == '__main__':
    main()