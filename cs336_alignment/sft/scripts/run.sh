python cs336_alignment/sft/sft_train.py \
    --use_per_token_loss \
    --use_wandb \
    --data_path data/MATH/sft.jsonl 

python cs336_alignment/sft/sft_train.py \
    --use_per_token_loss \
    --use_wandb \
    --eval_freq 50 \
    --data_path data/MATH/sft_filtered.jsonl 


python cs336_alignment/sft/expert_iteration.py \
    --use_per_token_loss \
    --use_wandb \
    --eval_freq 50