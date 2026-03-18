import argparse
import random
from cs336_alignment.utils import load_sft_data

def sample_questions(args: argparse.Namespace):
    sft_data = load_sft_data(data_dir=args.sft_data_path)
    # 随机采样 args.batch_size 条数据
    sample_sft_data = random.sample(sft_data, args.batch_size)
    return sample_sft_data

def expert_iteration(args: argparse.Namespace):
    for ei_step in range(args.n_ei_steps):
        print(f"Starting Expert Iteration step {ei_step+1}/{args.n_ei_steps}...")
        sample_sft_data = sample_questions(args)
        

def main():
    argparser = argparse.ArgumentParser()
    argparser.add_argument('--n_ei_steps', type=int, default=5)
    argparser.add_argument('--batch_size', type=int, default=512)
    argparser.add_argument('--rollouts', type=int, default=4)
    argparser.add_argument('--sft_data_path', type=str, default='data/MATH')
    args = argparser.parse_args()
    expert_iteration(args)

if __name__ == '__main__':
    main()