import argparse
import wandb

class Logger:
    def __init__(self, args: argparse.Namespace):
        if hasattr(args, 'n_grpo_steps'): # 说明这是grpo的训练
            self.algo = "grpo-project"
        else:
            self.algo = "sft-project"
        
        if args.use_wandb:
            if hasattr(args, 'n_grpo_steps'): # 说明这是grpo的训练
                run_name = f"lr_sweep_lr_{args.lr}_loss_type_{args.loss_type}_epochs_per_rollout_batch_{args.epochs_per_rollout_batch}_train_batch_size_{args.train_batch_size}"
            elif hasattr(args, "n_ei_steps"): # 这说明是expert iteration的训练
                run_name = f"ei_rollouts_{args.rollouts}_epoches_{args.num_epochs}"
            # 下面的是普通的sft实验
            elif "filtered" in args.data_path:
                run_name = f"sft_num_train_entries_{args.num_entries}_eval_entries_{args.eval_entries}_using_filtered_data"
            else:
                run_name = f"sft_num_train_entries_{args.num_entries}_eval_entries_{args.eval_entries}"
            # 初始化此次wandb记录
            wandb.init(
                project=self.algo, 
                name=run_name,
                config=vars(args)
            )
            # 定义两个独立的 x 轴
            wandb.define_metric("train_step")  # 训练的 x 轴
            wandb.define_metric("eval_step")   # 评估的 x 轴
            # 绑定指标到对应的 x 轴
            wandb.define_metric("train/*", step_metric="train_step")
            wandb.define_metric("eval/*", step_metric="eval_step")

        self.args = args
        self.train_step = 0
        self.eval_step = 0

        # 计算loss
        self.avg_token_loss_per_step = 0.0
        # 统计梯度范数
        self.grad_norm_before_clip = 0.0
        # 用于统计per_token_entropy，等于一个batch的所有样本中response的token entropy总和除以所有样本的response长度之和
        self.total_entropy_sum = 0.0
        self.total_response_token_count = 0
        # 统计平均的response length
        self.total_response_length = 0
        self.total_samples = 0

    def log(self, metrics: dict):
        if self.args.use_wandb:
            wandb.log(metrics)