import json
import os
from typing import Callable, List
import torch
import argparse
from transformers import PreTrainedTokenizer, AutoTokenizer, PreTrainedModel, AutoModelForCausalLM
from torch.nn.utils.rnn import pad_sequence
from vllm import LLM, SamplingParams
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
from tqdm import tqdm

def load_math_problems_answers(split='validation', data_dir='data/MATH'):
    """
    Helper function to load MATH problems.
    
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

def load_sft_data(num_entries=7500, data_dir='data/MATH'):
    """
    Helper function to load MATH problems.
    
    Args:
        split: 'train' or 'validation'
        data_dir: Directory containing JSONL files
    
    Returns:
        List of problem dictionaries
    """
    filepath = os.path.join(data_dir, f'sft.jsonl')
    problems = []
    with open(filepath, 'r') as f:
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
) -> None:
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

def log_generations(model: PreTrainedModel,
                    tokenizer: PreTrainedTokenizer, 
                    eval_dataset: List[dict],
                    epoch_iter: int,
                    args: argparse.Namespace) -> None:
    """
    Generate responses from the model and log them alongside the prompts.
    """
    r1_zero_prompt_template = "A conversation between User and Assistant. The User asks a question, and the Assistant solves it. The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. The reasoning process is enclosed within <think> </think> and answer is enclosed within <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\nUser: {question}\nAssistant: <think>"
    # 构造得到 r1_zero_like_prompt
    problems_prompts = [r1_zero_prompt_template.format(question=problem_answer['problem']) 
                        for problem_answer in eval_dataset]
    # 构造 ground_truth，和sft_dataset中的格式一样，都是一个字符串，包含了完整的思考过程和答案
    ground_truth = [problem_answer['solution'] + '</think> <answer>' + problem_answer['answer'] + '</answer>'
                    for problem_answer in eval_dataset]
    
    log_item_list = []

    total_response_len = 0
    correct_response_count = 0
    correct_response_len = 0
    incorrect_response_count = 0
    incorrect_response_len = 0
    for i, prompt in enumerate(tqdm(problems_prompts, desc="log_generations")): # 只查看前32条的效果
        inputs = tokenizer(prompt, 
                              return_tensors='pt').to(model.device)
        prompt_len = inputs['input_ids'].shape[-1]
        output_ids = model.generate(**inputs, 
                                    pad_token_id=tokenizer.eos_token_id,)[0][prompt_len:] #[0]表示取出生成的那个序列，返回一维的tensor，[prompt_len:]表示切掉prompt部分 
        output_text = tokenizer.decode(output_ids, skip_special_tokens=True)
        metrics = r1_zero_reward_fn(output_text, ground_truth[i])
        
        # The average token entropy of the response.
        tokenized_data = tokenize_prompt_and_output(
            prompt_strs=[prompt],
            output_strs=[ground_truth[i]],
            tokenizer=tokenizer
        )
        token_entropy = get_response_log_probs(
            model=model,
            input_ids=tokenized_data['input_ids'].to(model.device),
            labels=tokenized_data['labels'].to(model.device),
            return_token_entropy=True
        )['token_entropy'][0] # 只有一条数据
        response_mask = tokenized_data['response_mask'][0] # # 只有一条数据
        token_entropy_response = token_entropy * response_mask.to(model.device) # 将response部分的token_entropy保留下来，prompt部分的token_entropy置为0
        mean_token_entroy = torch.mean(token_entropy_response).item() # 计算response部分的平均token_entropy

        # 按照metric来计算response长度
        total_response_len += len(output_text)
        if metrics['reward'] == 1.0: # 答案正确
            correct_response_count += 1
            correct_response_len += len(output_text)
        else:
            incorrect_response_count += 1
            incorrect_response_len += len(output_text)

        # 计算reponse中token的平均困惑度

        log_item = {
            "prompt": prompt,
            "generation": output_text,
            "ground_truth": ground_truth[i],
            "reward information": metrics,
            "mean_token_entropy": mean_token_entroy
        }
        log_item_list.append(log_item)

    average_response_len = total_response_len / (correct_response_count + incorrect_response_count)
    average_correct_response_len = correct_response_len / correct_response_count if correct_response_count > 0 else 0
    average_incorrect_response_len = incorrect_response_len / incorrect_response_count if incorrect_response_count > 0 else 0
    response_info = {
        "average_response_len": average_response_len,
        "average_correct_response_len": average_correct_response_len,
        "average_incorrect_response_len": average_incorrect_response_len
    }

    output_file = os.path.join(args.log_dir, f"num_entries_{args.num_entries}_epoch_{epoch_iter}_generations.jsonl")
    with open(output_file, "w") as f:
        for item in log_item_list:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
        # 写入response_info
        f.write(json.dumps(response_info, ensure_ascii=False) + "\n")
    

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