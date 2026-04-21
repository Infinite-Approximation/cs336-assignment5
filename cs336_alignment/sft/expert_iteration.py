import argparse
import random
import torch

from typing import List
from vllm import LLM, SamplingParams
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
from cs336_alignment.sft.data_filter import generate_and_filter_wrong_data
from cs336_alignment.sft.sft_dataset import TrainDataset, collate_fn
from cs336_alignment.sft.sft_train import sft_train
from cs336_alignment.sft.vllm_startup import init_vllm, load_policy_into_vllm_instance
from cs336_alignment.sft.logger import Logger
from cs336_alignment.utils import load_math_problems_answers, load_sft_data, sample_questions
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LinearLR

def expert_iteration(args: argparse.Namespace):
    logger = Logger(args)
    sampling_params = SamplingParams(
        temperature=args.sampling_temperature,
        max_tokens=args.sampling_max_tokens,
        min_tokens=args.sampling_min_tokens,
        n=args.rollouts,
        seed=42,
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
        seed=42,
        gpu_memory_utilization=0.65
    )
    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Math-1.5B")
    # 测评数据集，从data/MATH/validation.jsonl中加载
    eval_dataset = load_math_problems_answers(split='validation')  
    # optimizer
    optimizer = torch.optim.AdamW(params=model.parameters(), lr=args.lr)

    for ei_step in range(args.n_ei_steps):
        print(f"Starting Expert Iteration step {ei_step+1}/{args.n_ei_steps}...")
        sample_sft_data = sample_questions(args.data_path, args.n_prompts_per_rollout_batch)
        load_policy_into_vllm_instance(model, model_for_sample)
        filtered_sft_data = generate_and_filter_wrong_data(
            vllm_model=model_for_sample,
            reward_fn=r1_zero_reward_fn,
            prompts=[item['input'] for item in sample_sft_data],
            ground_truth=[item['output'] for item in sample_sft_data],
            sampling_params=sampling_params,
            save_ground_truth=False, # 保留模型自己的回答
        )
        print(f"Generated and filtered data for EI step {ei_step+1}: \
              {len(filtered_sft_data)} samples from {len(sample_sft_data) * args.rollouts} samples.")
        # 进行SFT训练
        train_dataset = TrainDataset(records=filtered_sft_data)
        micro_batch_size = args.batch_size // args.gradient_accumulation_steps
        train_dataloader = DataLoader(train_dataset, batch_size=micro_batch_size, 
                                  collate_fn=collate_fn, shuffle=True)
        
        sft_train(
            model=model,
            model_for_eval=model_for_sample,
            tokenizer=tokenizer,
            train_dataloader=train_dataloader,
            eval_dataset=eval_dataset,
            optimizer=optimizer,
            args=args,
            logger=logger
        )

def main():
    argparser = argparse.ArgumentParser()
    # 下面是expert iteration要用的参数

    argparser.add_argument('--n_ei_steps', type=int, default=5)
    argparser.add_argument('--n_prompts_per_rollout_batch', type=int, default=1024)
    argparser.add_argument('--rollouts', type=int, default=4)

    # 采样参数
    argparser.add_argument('--sampling_temperature', type=float, default=1.0)
    argparser.add_argument('--sampling_max_tokens', type=int, default=512)
    argparser.add_argument('--sampling_min_tokens', type=int, default=4)

    # 下面是sft_train.py中的参数，用于sft_train函数

    # num_epoch
    argparser.add_argument('--num_epochs', type=int, default=10)
    # device
    argparser.add_argument('--device', type=str, default='cuda:0')
    # eval_ferq
    argparser.add_argument('--eval_freq', type=int, default=100)
    # 数据集参数
    argparser.add_argument('--data_path', type=str, default='data/MATH/sft.jsonl')
    argparser.add_argument('--num_entries', type=int, default=7500) # 最多是5832条，由于显存的原因过滤了过长的数据
    # 优化参数
    argparser.add_argument('--batch_size', type=int, default=32)
    argparser.add_argument('--gradient_accumulation_steps', type=int, default=16)
    argparser.add_argument('--lr', type=float, default=1e-4)
    # use wandb
    argparser.add_argument('--use_wandb', action='store_true')
    # per_token_loss
    argparser.add_argument('--use_per_token_loss', action='store_true')
    # log保存路径
    argparser.add_argument('--log_dir', type=str, default='cs336_alignment/sft/log')
    argparser.add_argument('--eval_entries', type=int, default=5000) # 评估时使用的样本数量
    # checkpoint 保存路径
    argparser.add_argument('--checkpoint_dir', type=str, default='cs336_alignment/sft/checkpoint')

    args = argparser.parse_args()
    expert_iteration(args)

if __name__ == '__main__':
    main()