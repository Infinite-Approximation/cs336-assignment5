import argparse
import torch
from vllm import SamplingParams
import wandb
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.utils.data import DataLoader
from cs336_alignment.sft.sft_dataset import SFTDataset, collate_fn
from cs336_alignment.utils import (
    load_math_problems_answers,
    log_generations,
    tokenize_prompt_and_output, 
    get_response_log_probs,
    sft_microbatch_train_step,
    evaluate_vllm
)
from torch.optim.lr_scheduler import LinearLR
from cs336_alignment.sft.vllm_startup import init_vllm, load_policy_into_vllm_instance
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn

def train(args: argparse.Namespace):
    if args.use_wandb:
        run_name = f"sft_num_train_entries_{args.num_entries}_eval_entries_{args.eval_entries}"
        wandb.init(
            project='sft-project', 
            name=run_name,
            config=vars(args)
        )
        # 定义两个独立的 x 轴
        wandb.define_metric("train_step")  # 训练的 x 轴
        wandb.define_metric("eval_step")   # 评估的 x 轴
        # 绑定指标到对应的 x 轴
        wandb.define_metric("train/*", step_metric="train_step")
        wandb.define_metric("eval/*", step_metric="eval_step")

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

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Math-1.5B")
    # 数据集
    train_dataset = SFTDataset(args.data_path, args.num_entries)
    micro_batch_size = args.batch_size // args.gradient_accumulation_steps
    train_dataloader = DataLoader(train_dataset, batch_size=micro_batch_size, 
                                  collate_fn=collate_fn, shuffle=True)
    eval_dataset = load_math_problems_answers(split='validation')
    # 优化器
    optimizer = torch.optim.AdamW(params=model.parameters(), lr=args.lr)
    # scheduler
    # 前 10 步 warmup，从 0.1*lr 线性增加到 lr
    warmup_steps = 10
    scheduler = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_steps)

    train_step = 0
    micro_loss_sum = 0.0
    for epoch in range(args.num_epochs):
        for i, batch_data in enumerate(train_dataloader): # 每次只取一个micro_batch的数据
            train_data = tokenize_prompt_and_output(
                prompt_strs=batch_data['prompts'],
                output_strs=batch_data['responses'],
                tokenizer=tokenizer
            )
            # 得到response中每个单词的log_prob
            log_probs = get_response_log_probs(
                model=model,
                input_ids=train_data['input_ids'].to(args.device),
                labels=train_data['labels'].to(args.device)
            )['log_probs']

            scaled_sample_loss, metadata = sft_microbatch_train_step(
                policy_log_probs=log_probs,
                response_mask=train_data['response_mask'].to(args.device),
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                per_token_loss=args.use_per_token_loss
            )
            unscaled_micro_loss = scaled_sample_loss.item() * args.gradient_accumulation_steps
            micro_loss_sum += unscaled_micro_loss

            if (i + 1) % args.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step() 
                optimizer.zero_grad()
                torch.cuda.empty_cache()
                train_step += 1

                step_avg_loss = micro_loss_sum / args.gradient_accumulation_steps

                print(f"Epoch {epoch}, Step {train_step}, \
                      Loss: {step_avg_loss:.4f}" )
                if args.use_wandb:
                    wandb.log({
                        "train/loss": step_avg_loss,
                        "train_step": train_step
                    })

                micro_loss_sum = 0.0
        # 每个epoch结束后进行评估和log
        load_policy_into_vllm_instance(model, model_for_eval)
        evaluate(model_for_eval, eval_dataset[:args.eval_entries], args, eval_step=epoch)
        log_generations(
            model=model,
            tokenizer=tokenizer,
            eval_dataset=eval_dataset[:4], # 只查看前4条的效果,
            epoch_iter=epoch,
            args=args
        )
    
    # 保存checkpoint
    checkpoint_path = f"{args.checkpoint_dir}/num_entries_{args.num_entries}.pt"
    model.save_pretrained(save_directory=checkpoint_path)
    tokenizer.save_pretrained(save_directory=checkpoint_path)

def evaluate(model, eval_dataset, args, eval_step):
    r1_zero_prompt_template = "A conversation between User and Assistant. The User asks a question, and the Assistant solves it. The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. The reasoning process is enclosed within <think> </think> and answer is enclosed within <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\nUser: {question}\nAssistant: <think>"
    problems_prompts = [r1_zero_prompt_template.format(question=problem_answer['problem']) 
                        for problem_answer in eval_dataset]
    ground_truth = [problem_answer['answer'] for problem_answer in eval_dataset]
    eval_sampling_params = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=1024)
    format_correct_ratio, answer_correct_ratio = evaluate_vllm(
        vllm_model=model,
        reward_fn=r1_zero_reward_fn,
        prompts=problems_prompts,
        ground_truth=ground_truth,
        eval_sampling_params=eval_sampling_params
    )
    print(f"Evaluation results - Format Correct Ratio: {format_correct_ratio:.4f}, \
          Answer Correct Ratio: {answer_correct_ratio:.4f}")
    
    if args.use_wandb:
        wandb.log({
            "eval/format_correct_ratio": format_correct_ratio,
            "eval/answer_correct_ratio": answer_correct_ratio,
            "eval_step": eval_step
        })
            

def main():
    argparser = argparse.ArgumentParser()
    # num_epoch
    argparser.add_argument('--num_epochs', type=int, default=5)
    # device
    argparser.add_argument('--device', type=str, default='cuda:0')
    # eval_ferq，暂时没使用，因为是在每个epoch结束的时候进行评估的
    argparser.add_argument('--eval_freq', type=int, default=4)
    # 数据集参数
    argparser.add_argument('--data_path', type=str, default='data/MATH')
    argparser.add_argument('--num_entries', type=int, default=5832) # 最多是5832条，由于显存的原因过滤了过长的数据
    # 优化参数
    argparser.add_argument('--batch_size', type=int, default=32)
    argparser.add_argument('--lr', type=float, default=2e-5)
    argparser.add_argument('--gradient_accumulation_steps', type=int, default=8)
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

    train(args)

if __name__ == '__main__':
    main()