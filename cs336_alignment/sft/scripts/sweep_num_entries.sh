# num_entries_list=(128 256 512 1024 5832)
num_entries_list=(5832)
for num_entries in "${num_entries_list[@]}"
do
    echo "Running with num_entries = $num_entries"
    python cs336_alignment/sft/sft_train.py \
        --use_per_token_loss \
        --use_wandb \
        --data_path data/MATH/sft.jsonl \
        --num_entries $num_entries \
        --eval_freq 50
done