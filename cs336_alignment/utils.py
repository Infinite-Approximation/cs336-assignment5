import json
import os
import random
from typing import Callable, List
from git import Tuple
import numpy as np
import torch
import argparse
from transformers import PreTrainedTokenizer, AutoTokenizer, PreTrainedModel, AutoModelForCausalLM
from torch.nn.utils.rnn import pad_sequence
from vllm import LLM, SamplingParams
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
from tqdm import tqdm

def load_math_problems_answers(split='validation', data_dir='data/MATH'):
    """
    单条数据格式为： {"problem": ..., "answer": ..., "level": ..., "type": ...}
    
    Args:
        split: 'train' or 'validation'
        data_dir: Directory containing JSONL files
    
    Returns:
        List of problem dictionaries
    """
    filepath = os.path.join(data_dir, f'{split}.jsonl')
    problems = []
    with open(filepath, 'r') as f:
        for line in f:
            problems.append(json.loads(line))
    return problems

def load_sft_data(num_entries=7500, data_path='data/MATH/sft.jsonl'):
    """
    Helper function to load MATH problems.
    
    Args:
        split: 'train' or 'validation'
        data_dir: Directory containing JSONL files
    
    Returns:
        List of problem dictionaries
    """
    problems = []
    with open(data_path, 'r') as f:
        for line in f:
            problems.append(json.loads(line))
    return problems[:num_entries]


def generate_prompts_using_r1_zero_prompt(split='validation', data_dir='data/MATH'):
    problems_answers = load_math_problems_answers(split, data_dir)
    r1_zero_prompt_template = "A conversation between User and Assistant. The User asks a question, and the Assistant solves it. The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. The reasoning process is enclosed within <think> </think> and answer is enclosed within <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\nUser: {question}\nAssistant: <think>"
    prompts = []
    ground_truth = []
    for problem_answer in problems_answers:
        r1_zero_prompt = r1_zero_prompt_template.format(question=problem_answer['problem'])
        prompts.append(r1_zero_prompt)
        ground_truth.append(problem_answer['answer'])
    return prompts, ground_truth

def tokenize_prompt_and_output(
    prompt_strs: List[str],
    output_strs: List[str],
    tokenizer: PreTrainedTokenizer,
) -> dict[str, torch.Tensor]:
    """
    Tokenize the prompt and output strings, and construct a mask that is 1 for the response 
    tokens and 0 for other tokens (prompt or padding).

    Args:
        prompt_strs: List of prompt strings.
        output_strs: List of output strings.
        tokenizer: Tokenizer to use for tokenization.

    Returns:
        dict[str, torch.Tensor]. Let prompt_and_output_lens be a list containing the lengths 
        of the tokenized prompt and output strings. Then the returned dictionary should have 
        the following keys:
        
        - input_ids: torch.Tensor of shape (batch_size, max(prompt_and_output_lens) - 1):
            the tokenized prompt and output strings, with the final token sliced off.
        - labels: torch.Tensor of shape (batch_size, max(prompt_and_output_lens) - 1):
            shifted input ids, i.e., the input ids without the first token.
        - response_mask: torch.Tensor of shape (batch_size, max(prompt_and_output_lens) - 1):
            a mask on the response tokens in the labels.

        原始序列（拼接后）:
        [P1, P2, P3, O1, O2]  长度 = prompt_len + output_len = 5

        ↓ 切片

        input_ids:  [P1, P2, P3, O1]     长度 = 5-1 = 4
        labels:     [P2, P3, O1, O2]     长度 = 5-1 = 4
        mask:       [0,  0,  1,  1 ]     长度 = 5-1 = 4
                    ↑prompt↑  ↑output↑
                    
        # 模型输入: P1 → 预测 P2
        #           P2 → 预测 P3
        #           P3 → 预测 O1  (prompt→output 的过渡)
        #           O1 → 预测 O2  (output 内部)
    """

    input_ids_list, labels_list, response_mask_list = [], [], []
    for (prompt_str, output_str) in zip(prompt_strs, output_strs):
        prompt_ids = tokenizer.encode(prompt_str)
        output_ids = tokenizer.encode(output_str)
        # 获取full_ids
        full_ids = prompt_ids + output_ids
        input_ids_list.append(torch.tensor(full_ids)) # 这里要注意不能先 full_ids[:-1]，因为这样会导致让小的序列的最后一个元素被截掉，填充padding_token，这样不符合测试要求
        labels_list.append(torch.tensor(full_ids[1:]))
        # 计算mask
        prompt_mask_len = len(prompt_ids) - 1
        output_mask_len = len(output_ids)
        mask = [0] * prompt_mask_len + [1] * output_mask_len
        response_mask_list.append(torch.tensor(mask))

    # 进行padding操作
    input_ids = pad_sequence(input_ids_list, batch_first=True, padding_value=tokenizer.pad_token_id)[:, :-1] # 在这里进行截取
    labels = pad_sequence(labels_list, batch_first=True, padding_value=tokenizer.pad_token_id) # F.cross_entory 默认不计算值为 -100 处的loss
    response_mask = pad_sequence(response_mask_list, batch_first=True, padding_value=0)

    return {
        "input_ids": input_ids,
        "labels": labels,
        "response_mask": response_mask
    }


def compute_entropy(logits: torch.Tensor) -> torch.Tensor:
    """
    Get the entropy of the next-token predictions (i.e., entropy over the vocabulary dimension).

    Args:
        logits: torch.Tensor of shape (batch_size, sequence_length, vocab_size) containing unnormalized logits.

    Returns:
        torch.Tensor of shape (batch_size, sequence_length). The entropy for each next-token prediction.
    """
    ln_probs = torch.log_softmax(logits, dim=-1)
    probs = torch.exp(ln_probs)
    next_token_entropy = -1 * torch.sum(probs * ln_probs, dim=-1)
    return next_token_entropy

def get_response_log_probs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False,
) -> dict[str, torch.Tensor]:
    """
    Get per-token conditional log-probabilities (given the previous tokens) from a 
    causal language model, and optionally the entropy of the model's next-token distribution.

    Args:
        model: HuggingFace model used for scoring (placed on the correct device and 
            in inference mode if gradients should not be computed).
        input_ids: torch.Tensor of shape (batch_size, sequence_length), concatenated 
            prompt + response tokens as produced by your tokenization method.
        labels: torch.Tensor of shape (batch_size, sequence_length), labels as produced 
            by your tokenization method.
        return_token_entropy: If True, also return per-token entropy by calling 
            compute_entropy.

    Returns:
        dict[str, torch.Tensor].
            - "log_probs": shape (batch_size, sequence_length), conditional log-probabilities
              log pθ(xt | x<t).
            - "token_entropy": optional, shape (batch_size, sequence_length), per-token entropy
              for each position (present only if return_token_entropy=True).
    """
    logits = model(input_ids).logits
    log_probs_all = torch.log_softmax(logits, dim=-1)
    # 按照labels从log_probs_all中取出数值，log_probs[i][j] = log_probs_all[i][j][labels[i][j]]
    log_probs = torch.gather(log_probs_all, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    if return_token_entropy:
        return {
            "log_probs": log_probs,
            "token_entropy": compute_entropy(logits)
        }
    return {
        "log_probs": log_probs,
    }

def masked_normalize(
    tensor: torch.Tensor,
    mask: torch.Tensor,
    normalize_constant: float = 1.0,
    dim: int | None = None,
) -> torch.Tensor:
    """
    Sum over a dimension and normalize by a constant, considering only those elements where mask == 1.

    Args:
        tensor: torch.Tensor, the tensor to sum and normalize.
        mask: torch.Tensor, same shape as tensor; positions with 1 are included in the sum.
        normalize_constant: float, the constant to divide by for normalization.
        dim: int | None, the dimension to sum along before normalization. If None, sum over all dimensions.

    Returns:
        torch.Tensor, the normalized sum, where masked elements (mask == 0) don't contribute to the sum.
    """
    return torch.sum(tensor * mask, dim=dim) / normalize_constant

def sft_microbatch_train_step(
    policy_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    gradient_accumulation_steps: int,
    normalize_constant: float = 1.0,
    per_token_loss: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Execute a forward-and-backward pass on a microbatch.

    Args:
        policy_log_probs: torch.Tensor of shape (batch_size, sequence_length), 
            per-token log-probabilities from the SFT policy being trained.
            注意，这个 sequence_length 已经是 L - 1 了
        response_mask: torch.Tensor of shape (batch_size, sequence_length), 
            1 for response tokens, 0 for prompt/padding.
        gradient_accumulation_steps: int, number of microbatches per optimizer step.
        normalize_constant: float, the constant by which to divide the sum. 
            It is fine to leave this as 1.0.

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor]]:
            - loss: scalar tensor. The microbatch loss, adjusted for gradient accumulation.
            - metadata: Dict with metadata from the underlying loss call, and any other 
              statistics you might want to log.
    """
    batch_size = policy_log_probs.shape[0]
    # token级别的loss
    if per_token_loss:
        seq_num_tokens = response_mask.sum(dim=-1)
        seq_loss = -1 * masked_normalize(tensor=policy_log_probs, 
                                    mask=response_mask, 
                                    normalize_constant=normalize_constant, 
                                    dim=-1
                                    ) / seq_num_tokens 
        loss = torch.mean(seq_loss) / gradient_accumulation_steps
    # sequence级别的loss
    else:
        loss = -1 * masked_normalize(tensor=policy_log_probs, 
                                    mask=response_mask, 
                                    normalize_constant=normalize_constant, 
                                    dim=None
                                    ) / batch_size / gradient_accumulation_steps
    loss.backward()
    return (loss, {})

def evaluate_vllm(
    vllm_model: LLM,
    reward_fn: Callable[[str, str], dict[str, float]],
    prompts: List[str],
    ground_truth: List[str],
    eval_sampling_params: SamplingParams,
    save_eval_results: bool = False,
    save_path: str = 'eval_results.jsonl'
) -> Tuple[float, float]:
    """
    Evaluate a language model on a list of prompts,
    compute evaluation metrics, and serialize results to disk.
    """
    outputs = vllm_model.generate(prompts=prompts, sampling_params=eval_sampling_params, use_tqdm=True)
    results = []
    # 正确率指标，分为 格式正确 和 答案正确(前提是格式正确)
    format_correct_count = 0
    answer_correct_count = 0

    for i, output in enumerate(outputs):
        response_text = output.outputs[0].text
        metrics = reward_fn(response_text, ground_truth[i])
        result = {
            'prompts': prompts[i],
            'generation': response_text,
            'metrics': metrics
        }
        results.append(result)
        format_correct_count += int(metrics['format_reward'])
        answer_correct_count += int(metrics['answer_reward'])
  
    # 保存结果
    if save_eval_results:
        with open(save_path, 'w') as f:
            for result in results:
                f.write(json.dumps(result) + '\n')

    format_correct_ratio = format_correct_count / len(prompts)
    answer_correct_ratio = answer_correct_count / len(prompts)
    return format_correct_ratio, answer_correct_ratio

def log_generations(model_for_eval: LLM,
                    eval_dataset: List[dict],
                    train_step: int,
                    args: argparse.Namespace) -> None:
    """
    Generate responses from the model and log them alongside the prompts.
    """
    eval_dataset = random.sample(eval_dataset, 32) # 采样32个问题进行日志记录
    # 由于eval dataset中的problem是原始的，所以需要用r1_zero_prompt_template对每个problem进行加工
    r1_zero_prompt_template = "A conversation between User and Assistant. The User asks a question, and the Assistant solves it. The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. The reasoning process is enclosed within <think> </think> and answer is enclosed within <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\nUser: {question}\nAssistant: <think>"
    prompts = [r1_zero_prompt_template.format(question=item['problem']) 
                        for item in eval_dataset]
    # 构造 ground_truth，和sft_dataset中的格式一样，都是一个字符串，包含了完整的思考过程和答案
    ground_truth = [item['solution'] + '</think> <answer>' + item['answer'] + '</answer>'
                    for item in eval_dataset]
    
    sample_params = SamplingParams(
        temperature=1.0,
        seed=args.seed,
        stop=["</answer>"],
        include_stop_str_in_output=True
    )
    _, response, _ = sample_responses(
        vllm_model=model_for_eval,
        prompts=prompts,
        ground_truth=ground_truth,
        sampling_params=sample_params
    )

    log_file = os.path.join(args.log_dir, f'generations_step_{train_step}.jsonl')
    with open(log_file, 'w') as f:
        for i in range(len(prompts)):
            reward = r1_zero_reward_fn(response[i], ground_truth[i])
            log_item = {
                "prompt": prompts[i],       
                "generation": response[i],
                "ground_truth": ground_truth[i],
                "reward": reward
            }
            f.write(json.dumps(log_item) + '\n')
    
def sample_questions(data_path, n_prompts_per_rollout_batch):
    sft_data = load_sft_data(data_path=data_path)
    # 随机采样 args.batch_size 条数据
    sample_sft_data = random.sample(sft_data, n_prompts_per_rollout_batch)
    return sample_sft_data


def sample_responses(
    vllm_model: LLM,
    prompts: List[str],
    ground_truth: List[str],
    sampling_params: SamplingParams,
) -> Tuple[List[str], List[str], List[str]]:
    outputs = vllm_model.generate(prompts=prompts, sampling_params=sampling_params, use_tqdm=True)
    repeated_prompts = []
    rollout_responses = []
    repeated_ground_truths = []
    for i, output in enumerate(outputs):
        # 对于每个prompts，可能会有多个采样结果（如果 sampling_params.n > 1），所以需要遍历每个生成的结果
        for j in range(sampling_params.n):
            repeated_prompts.append(prompts[i])
            response_text = output.outputs[j].text
            rollout_responses.append(response_text)
            repeated_ground_truths.append(ground_truth[i])

    return repeated_prompts, rollout_responses, repeated_ground_truths

def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # cuDNN 算法选择在不同运行中可能不同，这里固定为可复现设置。
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == '__main__':
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-Math-1.5B",
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="cuda:0"
    )
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Math-1.5B")
    eval_dataset = load_math_problems_answers(split='validation')
    log_generations(
        model=model,
        tokenizer=tokenizer,
        eval_dataset=eval_dataset,
        epoch_iter=0,
        args=argparse.Namespace(log_dir='cs336_alignment/sft/log', num_entries=128)
    )