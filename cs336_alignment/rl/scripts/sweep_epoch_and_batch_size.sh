epochs_per_rollout_batch_list=(3)
train_batch_size_list=(256)
micro_batch_size=2
for epochs_per_rollout_batch in "${epochs_per_rollout_batch_list[@]}"; do
    for train_batch_size in "${train_batch_size_list[@]}"; do
        echo "Running with epochs_per_rollout_batch=${epochs_per_rollout_batch} and train_batch_size=${train_batch_size}"
        python cs336_alignment/rl/grpo_trainer.py \
            --use_wandb \
            --n_grpo_steps 50 \
            --lr 1e-5 \
            --eval_freq 2 \
            --loss_type grpo_clip \
            --mask_normalize_type normalize \
            --epochs_per_rollout_batch ${epochs_per_rollout_batch} \
            --train_batch_size ${train_batch_size} \
            --no_use_std_normalization  \
            --gradient_accumulation_steps $((train_batch_size / micro_batch_size))
    done
done