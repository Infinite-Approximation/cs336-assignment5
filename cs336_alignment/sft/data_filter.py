import json
from typing import Callable, Optional

from git import List
from vllm import LLM, SamplingParams

from cs336_alignment.sft.vllm_startup import init_vllm
from cs336_alignment.utils import load_sft_data
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn

def generate_and_filter_wrong_data(
    vllm_model: LLM,
    reward_fn: Callable[[str, str], dict[str, float]],
    prompts: List[str],
    ground_truth: List[str],
    sampling_params: SamplingParams,
    save_ground_truth: bool = True, # 是保留ground_truth还是模型自己生成的response
    save_path: Optional[str] = None, 
) -> List[dict]:
    """
    这个函数的作用是：对于给定的一批 prompts 和对应的 ground truth(sft类型的)，使用 vllm_model 生成模型的输出，
    然后使用 reward_fn 来评估模型输出的正确性，最后过滤出 reward 为 1.0 的样本(可能为空)，
    并将这些样本保存到文件中（如果提供了 save_path）。
    """
    outputs = vllm_model.generate(prompts=prompts, sampling_params=sampling_params, use_tqdm=True)
    results = []
    for i, output in enumerate(outputs):
        # 对于每个prompts，可能会有多个采样结果（如果 sampling_params.n > 1），所以需要遍历每个生成的结果
        for j in range(sampling_params.n):
            response_text = output.outputs[j].text
            metrics = reward_fn(response_text, ground_truth[i])
            if metrics['reward'] == 1.0:
                result = {
                    "input": prompts[i],
                    "output": ground_truth[i] if save_ground_truth else response_text,
                }
                results.append(result)

    if save_path is not None:
        # 可以将 results 保存到文件中，供后续使用
        with open(save_path, 'w') as f:
            for item in results:
                f.write(json.dumps(item) + '\n')
        print(f"Saved filtered data to {save_path}")

    return results

def main():
    sft_data = load_sft_data()
    prompts = [item['input'] for item in sft_data]
    ground_truth = [item['output'] for item in sft_data]
    # 构造采样参数
    sampling_params = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=1024)
    sampling_params.stop = ["</answer>"]
    sampling_params.include_stop_str_in_output = True
    # 创建模型
    llm = init_vllm(
        model_id="Qwen/Qwen2.5-Math-1.5B",
        device="cuda:0",
        seed=42,
        gpu_memory_utilization=0.65,
    )
    generate_and_filter_wrong_data(
        vllm_model=llm,
        reward_fn=r1_zero_reward_fn,
        prompts=prompts,
        ground_truth=ground_truth,
        sampling_params=sampling_params,
        save_ground_truth=True,
        save_path="data/MATH/sft_filtered.jsonl"
    )

if __name__ == '__main__':
    main()