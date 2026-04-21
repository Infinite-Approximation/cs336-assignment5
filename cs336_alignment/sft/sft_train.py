import argparse
from typing import List
import torch
from vllm import LLM, SamplingParams
import wandb
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.utils.data import DataLoader
from cs336_alignment.sft.sft_dataset import TrainDataset, collate_fn
from cs336_alignment.utils import (
    load_math_problems_answers,
    log_generations,
    masked_normalize,
    tokenize_prompt_and_output, 
    get_response_log_probs,
    sft_microbatch_train_step,
    evaluate_vllm
)
from torch.optim.lr_scheduler import LinearLR
from cs336_alignment.sft.vllm_startup import init_vllm, load_policy_into_vllm_instance
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
from cs336_alignment.sft.logger import Logger

def sft_train(
    model: AutoModelForCausalLM,
    model_for_eval: LLM, 
    tokenizer: AutoTokenizer,
    train_dataloader: DataLoader,
    eval_dataset: List[dict],
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    logger: Logger = None
):
    micro_loss_sum = 0.0
    # 用来计算batch_size个样本(一个step)的平均token entropy
    total_entropy_sum = 0.0
    total_response_token_count = 0
    for epoch in range(args.num_epochs): # 每个epoch需要遍历整个数据集
        for i, batch_data in enumerate(train_dataloader): # 每次只取一个micro_batch的数据，取 args.gradient_accumulation_steps 个 micro_batch 进行一次梯度更新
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
            scaled_loss, _ = sft_microbatch_train_step(
                policy_log_probs=log_probs,
                response_mask=train_data['response_mask'].to(args.device),
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                per_token_loss=args.use_per_token_loss
            )
            unscaled_micro_loss = scaled_loss.item() * args.gradient_accumulation_steps
            micro_loss_sum += unscaled_micro_loss

            # token_entory用于计算不确定度
            token_entropy = log_probs_and_token_entropy['token_entropy']
            micro_entropy_sum = masked_normalize(token_entropy, train_data['response_mask'].to(args.device))
            total_entropy_sum += micro_entropy_sum.item()
            total_response_token_count += train_data['response_mask'].sum().item()

            if (i + 1) % args.gradient_accumulation_steps == 0:
                logger.train_step += 1 # 这说明在batch_size个数据上面完成了一次训练
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
                torch.cuda.empty_cache()
                # 这个minibatch中每个token / sample 的loss
                step_avg_loss = micro_loss_sum / args.gradient_accumulation_steps

                print(f"Epoch {epoch+1}/{args.num_epochs}, Step {logger.train_step}, Loss: {step_avg_loss:.4f}, \
                      Avg Token Entropy: {total_entropy_sum / total_response_token_count:.4f}")
    
                if args.use_wandb:
                    logger.log({
                        # 等价于batch_size中每个样本的per token loss进行一次平均
                        # 但是更好的做法是对batch个样本的loss进行相加，然后除以总的token数
                        "train/loss": step_avg_loss,
                        # 这个就是更好的做法，将batch个样本中的response的token entropy相加，然后除以总的response token数
                        "train/avg_token_entropy": total_entropy_sum / total_response_token_count,
                        "train_step": logger.train_step
                    })

                micro_loss_sum = 0.0
                total_entropy_sum = 0.0
                total_response_token_count = 0

                if logger.train_step % args.eval_freq == 0:
                    # 每 args.eval_freq 步进行一次评估和记录生成效果
                    load_policy_into_vllm_instance(model, model_for_eval)
                    evaluate(model_for_eval, eval_dataset[:args.eval_entries], args, logger)
        
                    log_generations(
                        model_for_eval=model_for_eval,
                        eval_dataset=eval_dataset,
                        train_step=logger.train_step,
                        args=args
                    )
    
    # 保存checkpoint
    if hasattr(args, "n_ei_steps"): # 这说明是expert iteration的训练
        checkpoint_path = f"{args.checkpoint_dir}/ei_rollouts_{args.rollouts}_epoches_{args.num_epochs}.pt"
    # 下面的是普通的sft实验
    elif "filtered" in args.data_path:
        checkpoint_path = f"{args.checkpoint_dir}/num_entries_{args.num_entries}_using_filtered_data.pt"
    else:
        checkpoint_path = f"{args.checkpoint_dir}/num_entries_{args.num_entries}.pt"
    model.save_pretrained(save_directory=checkpoint_path)
    tokenizer.save_pretrained(save_directory=checkpoint_path)

def evaluate(model, eval_dataset, args, logger):
    r1_zero_prompt_template = "A conversation between User and Assistant. The User asks a question, and the Assistant solves it. The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. The reasoning process is enclosed within <think> </think> and answer is enclosed within <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\nUser: {question}\nAssistant: <think>"
    problems_prompts = [r1_zero_prompt_template.format(question=problem_answer['problem']) 
                        for problem_answer in eval_dataset]
    ground_truth = [problem_answer['answer'] for problem_answer in eval_dataset]
    eval_sampling_params = SamplingParams(temperature=1.0, 
                                          max_tokens=1024,
                                          stop=["</answer>"],
                                          include_stop_str_in_output=True,
                                          seed=args.seed)
    format_correct_ratio, answer_correct_ratio = evaluate_vllm(
        vllm_model=model,
        reward_fn=r1_zero_reward_fn,
        prompts=problems_prompts,
        ground_truth=ground_truth,
        eval_sampling_params=eval_sampling_params
    )
    print(f"Evaluation results - Format Correct Ratio: {format_correct_ratio:.4f}, \
          Answer Correct Ratio: {answer_correct_ratio:.4f}")
    
    logger.eval_step += 1
    if args.use_wandb:
        logger.log({
            "eval/format_correct_ratio": format_correct_ratio,
            "eval/answer_correct_ratio": answer_correct_ratio,
            "eval_step": logger.eval_step
        })


def train_reason_model(args: argparse.Namespace):
    """
    加载模型和数据，进行SFT训练
    """
    # 用于训练的模型
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-Math-1.5B",
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="cuda:0"
    )
    # 用于评估的模型，在另一台机器上面
    model_for_eval = init_vllm(
        model_id="Qwen/Qwen2.5-Math-1.5B",
        device='cuda:1',
        seed=42,
        gpu_memory_utilization=0.65
    )
    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Math-1.5B")
    # 数据集
    train_dataset = TrainDataset(args.data_path, args.num_entries)
    micro_batch_size = args.batch_size // args.gradient_accumulation_steps
    train_dataloader = DataLoader(train_dataset, batch_size=micro_batch_size, 
                                  collate_fn=collate_fn, shuffle=True)
    eval_dataset = load_math_problems_answers(split='validation')
    # 优化器
    optimizer = torch.optim.AdamW(params=model.parameters(), lr=args.lr)
    # scheduler

    # 开始训练
    sft_train(
        model=model,
        model_for_eval=model_for_eval,
        tokenizer=tokenizer,
        train_dataloader=train_dataloader,
        eval_dataset=eval_dataset,
        optimizer=optimizer,
        args=args,
        logger=Logger(args)
    )
            

def main():
    argparser = argparse.ArgumentParser()
    # num_epoch
    argparser.add_argument('--num_epochs', type=int, default=10)
    # device
    argparser.add_argument('--device', type=str, default='cuda:0')
    # eval_ferq
    argparser.add_argument('--eval_freq', type=int, default=10)
    # 数据集参数
    argparser.add_argument('--data_path', type=str, default='data/MATH/sft.jsonl')
    argparser.add_argument('--num_entries', type=int, default=228) # 最多是5832条，由于显存的原因过滤了过长的数据
    # 优化参数
    argparser.add_argument('--batch_size', type=int, default=32)
    argparser.add_argument('--lr', type=float, default=1e-4)
    argparser.add_argument('--gradient_accumulation_steps', type=int, default=16)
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
    # 这里规定 sft step = 300, 所以 num_epochs = 300 / (num_entries / batch_size)
    sft_step = 300
    args.num_epochs = sft_step // (args.num_entries // args.batch_size) + 1

    train_reason_model(args)

if __name__ == '__main__':
    main()