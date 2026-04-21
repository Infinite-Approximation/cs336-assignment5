python cs336_alignment/rl/grpo_trainer.py \
    --use_wandb \
    --n_grpo_steps 25 \
    --lr 3e-5 \
    --eval_freq 2 \
    --loss_type no_baseline

python cs336_alignment/rl/grpo_trainer.py \
    --use_wandb \
    --n_grpo_steps 25 \
    --lr 3e-5 \
    --eval_freq 2 \
    --loss_type reinforce_with_baseline