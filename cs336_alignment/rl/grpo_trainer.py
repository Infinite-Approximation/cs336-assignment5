import argparse
from typing import List
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams
from torch.utils.data import DataLoader
from cs336_alignment.rl.grpo import compute_group_normalized_rewards, compute_policy_gradient_loss, grpo_microbatch_train_step
from cs336_alignment.sft.logger import Logger
from cs336_alignment.sft.sft_dataset import TrainDataset, collate_fn
from cs336_alignment.sft.sft_train import evaluate
from cs336_alignment.sft.vllm_startup import init_vllm, load_policy_into_vllm_instance
from cs336_alignment.utils import get_response_log_probs, load_math_problems_answers, log_generations, masked_normalize, sample_questions, sample_responses, set_global_seed, tokenize_prompt_and_output
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn


def grpo_train_step(
    grpo_step: int,
    args: argparse.Namespace,
    model: AutoModelForCausalLM,
    model_for_sample: LLM, 
    tokenizer: AutoTokenizer,
    sampling_params: SamplingParams,
    optimizer: torch.optim.Optimizer,
    eval_dataset: List[str],
    logger: Logger
):
    print(f"Starting GRPO, step {grpo_step+1}/{args.n_grpo_steps}...")
    sample_data = sample_questions(args.data_path, args.n_prompts_per_rollout_batch)
    load_policy_into_vllm_instance(model, model_for_sample)
    repeated_prompts, rollout_responses, repeated_ground_truths = sample_responses(
        vllm_model=model_for_sample,
        prompts=[item['input'] for item in sample_data],
        ground_truth=[item['output'] for item in sample_data],
        sampling_params=sampling_params
    )

    train_dataset = TrainDataset.from_prompts_and_responses(repeated_prompts, rollout_responses)
    micro_train_batch_size = args.train_batch_size // args.gradient_accumulation_steps
    train_dataloader = DataLoader(train_dataset, batch_size=micro_train_batch_size, 
                                  collate_fn=collate_fn, shuffle=False)
    
    # 计算组间优势
    advantages, raw_reward, _ = compute_group_normalized_rewards(
        reward_fn=r1_zero_reward_fn,
        rollout_responses=rollout_responses,
        repeated_ground_truths=repeated_ground_truths,
        group_size=args.group_size,
        advantage_eps=args.advantage_eps,
        normalize_by_std=args.use_std_normalization
    )

    # 在更新之前应该对所有的数据计算一次 log_probs 作为 old_log_probs
    old_log_probs_list = [] # 这样可以使用下标索引到 old_log_probs

    for _, batch_data in enumerate(train_dataloader): 
        train_data = tokenize_prompt_and_output(
            prompt_strs=batch_data['prompts'],
            output_strs=batch_data['responses'],
            tokenizer=tokenizer
        )

        # 得到response中每个单词的log_prob
        # 注意这里得用 with torch.no_grad()，不能让 olg_log_probs 在计算图里面
        with torch.no_grad():
            old_log_probs = get_response_log_probs(
                model=model,
                input_ids=train_data['input_ids'].to(args.device),
                labels=train_data['labels'].to(args.device),
            )['log_probs']

        old_log_probs_list.append(old_log_probs)


    # 正式开始更新训练，更新参数
    for epoch in range(args.epochs_per_rollout_batch):
        for i, batch_data in enumerate(train_dataloader): 
            train_data = tokenize_prompt_and_output(
                prompt_strs=batch_data['prompts'],
                output_strs=batch_data['responses'],
                tokenizer=tokenizer
            )

            # 得到response中每个单词的log_prob
            log_probs_and_token_entropy = get_response_log_probs(
                model=model,
                input_ids=train_data['input_ids'].to(args.device),
                labels=train_data['labels'].to(args.device),
                return_token_entropy=True
            )
            log_probs = log_probs_and_token_entropy['log_probs']


            raw_reward_for_micro_step = raw_reward.view(-1, micro_train_batch_size)[i]
            advantages_for_micro_step = advantages.view(-1, micro_train_batch_size)[i]
            avg_token_loss_per_micro_step, metadata = grpo_microbatch_train_step(
                policy_log_probs = log_probs,
                response_mask = train_data['response_mask'].to(args.device),
                gradient_accumulation_steps = args.gradient_accumulation_steps,
                loss_type = args.loss_type,
                raw_rewards = raw_reward_for_micro_step.view(-1, 1).to(args.device),
                advantages = advantages_for_micro_step.view(-1, 1).to(args.device),
                old_log_probs = old_log_probs_list[i],
                cliprange = args.cliprange,
                mean_or_normalize=args.mask_normalize_type
            )
            logger.avg_token_loss_per_step += avg_token_loss_per_micro_step.item()

            # 计算token entropy
            token_entropy = log_probs_and_token_entropy['token_entropy']
            # 注意这里logger的变量需要 detach()，不然会占用过多的显存
            logger.total_entropy_sum += masked_normalize(token_entropy.detach(), train_data['response_mask'].to(args.device)).item()
            logger.total_response_token_count += train_data['response_mask'].sum().item()

            # 统计response length
            logger.total_response_length += train_data['response_mask'].sum().item()
            logger.total_samples += train_data['response_mask'].shape[0]

            if (i + 1) % args.gradient_accumulation_steps == 0:
                logger.train_step += 1
                logger.grad_norm_before_clip = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
                torch.cuda.empty_cache()

                print(f"Epoch {epoch+1}/{args.epochs_per_rollout_batch}, Step {logger.train_step}, \
                      Loss: {logger.avg_token_loss_per_step:.4f}")
                
                if args.use_wandb:
                    logger.log({
                        "train/loss": logger.avg_token_loss_per_step,
                        "train/grad_norm_before_clip": logger.grad_norm_before_clip.item(),
                        "train/avg_token_entropy": logger.total_entropy_sum / logger.total_response_token_count,
                        "train/avg_response_length": logger.total_response_length / logger.total_samples,
                        "train_step": logger.train_step
                    })

                    # off-policy 需要记录 clip_ratio
                    if metadata is not None:
                        logger.log({
                            "train/clip_ratio": metadata['clip_ratio'],
                            "train_step": logger.train_step
                        })                

                if logger.train_step % args.eval_freq == 0:
                    # 每 args.eval_freq 步进行一次评估和记录生成效果
                    load_policy_into_vllm_instance(model, model_for_sample)
                    evaluate(model_for_sample, eval_dataset[:args.eval_entries], args, logger)
                    
                    log_generations(
                        model_for_eval=model_for_sample,
                        eval_dataset=eval_dataset,
                        train_step=logger.train_step,
                        args=args
                    )

                logger.avg_token_loss_per_step = 0
                logger.total_entropy_sum = 0.0
                logger.total_response_token_count = 0
                logger.total_response_length = 0
                logger.total_samples = 0
                
def grpo_train(
    args: argparse.Namespace
):
    set_global_seed(args.seed)
    logger = Logger(args)

    sampling_params = SamplingParams(
        temperature=args.sampling_temperature,
        max_tokens=args.sampling_max_tokens,
        min_tokens=args.sampling_min_tokens,
        n=args.group_size,
        seed=args.seed,
        stop=["</answer>"],
        include_stop_str_in_output=True
    )
    # 用于训练的模型
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-Math-1.5B",
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="cuda:0"
    )
    # 用于评估的模型，在另一台机器上面
    model_for_sample = init_vllm(
        model_id="Qwen/Qwen2.5-Math-1.5B",
        device='cuda:1',
        seed=args.seed,
        gpu_memory_utilization=0.65
    )

    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Math-1.5B")

    # 优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.0,
        betas=(0.9, 0.95),
    )

    # 评估数据集
    eval_dataset = load_math_problems_answers(split='validation')
    
    for grpo_step in range(args.n_grpo_steps):
        grpo_train_step(
            grpo_step=grpo_step,
            args=args,
            model=model,
            model_for_sample=model_for_sample,
            tokenizer=tokenizer,
            sampling_params=sampling_params,
            optimizer=optimizer,
            eval_dataset=eval_dataset,
            logger=logger
        )

def main():
    argparser = argparse.ArgumentParser()
    argparser.add_argument('--seed', type=int, default=42)
    # 和 GRPO 相关的参数
    argparser.add_argument('--n_grpo_steps', type=int, default=5)
    argparser.add_argument('--rollout_batch_size', type=int, default=256) # 这个是指采样完成之后一共有多少数据，而不是对多少数据进行采样
    argparser.add_argument('--group_size', type=int, default=8)
    argparser.add_argument('--advantage_eps', type=float, default=1e-6)
    argparser.add_argument('--no_use_std_normalization', dest='use_std_normalization', action='store_false')
    argparser.add_argument("--loss_type", type=str, choices=["no_baseline", "reinforce_with_baseline", "grpo_clip"],
                           default="reinforce_with_baseline",
                           help="Loss type: no_baseline | reinforce_with_baseline | grpo_clip",
                           )
    argparser.add_argument('--cliprange', type=float, default=0.2)
    # 采样参数
    argparser.add_argument('--sampling_temperature', type=float, default=1.0)
    argparser.add_argument('--sampling_max_tokens', type=int, default=512)
    argparser.add_argument('--sampling_min_tokens', type=int, default=4)
    # 优化器参数
    argparser.add_argument('--lr', type=float, default=1e-5)
    # 训练参数
    argparser.add_argument('--epochs_per_rollout_batch', type=int, default=1)
    argparser.add_argument('--train_batch_size', type=int, default=256)
    argparser.add_argument('--gradient_accumulation_steps', type=int, default=128)
    # GPU显存占用
    argparser.add_argument('--gpu_memory_utilization', type=float, default=0.65)

    # device
    argparser.add_argument('--device', type=str, default='cuda:0')

    # data_path 
    argparser.add_argument('--data_path', type=str, default='data/MATH/sft.jsonl')

    # eval参数设置
    argparser.add_argument('--eval_freq', type=int, default=2)
    argparser.add_argument('--eval_entries', type=int, default=5000)

    # use wandb
    argparser.add_argument('--use_wandb', action='store_true')

    # log dir
    argparser.add_argument('--log_dir', type=str, default='cs336_alignment/rl/log')

    # mask mean or mask normalize
    argparser.add_argument('--mask_normalize_type', type=str, choices=['mean', 'normalize'], default='mean')

    args = argparser.parse_args()
    args.n_prompts_per_rollout_batch = args.rollout_batch_size // args.group_size
    grpo_train(args)

if __name__ == '__main__':
    main()