python cs336_alignment/rl/grpo_trainer.py \
    --use_wandb \
    --n_grpo_steps 100 \
    --lr 3e-5 \
    --eval_freq 5 \
    --loss_type reinforce_with_baseline \
    --mask_normalize_type normalize

python cs336_alignment/rl/grpo_trainer.py \
    --use_wandb \
    --n_grpo_steps 25 \
    --lr 3e-5 \
    --eval_freq 2 \
    --loss_type reinforce_with_baseline \
    --mask_normalize_type normalize \
    --no_use_std_normalization 