lrs=(1e-5 3e-5 5e-5 8e-5 1e-4 2e-4 3e-4)

for lr in "${lrs[@]}" 
do
    echo "Running with learning rate: $lr"
    python cs336_alignment/rl/grpo_trainer.py \
        --use_wandb \
        --n_grpo_steps 25 \
        --eval_freq 2 \
        --lr "$lr"
done