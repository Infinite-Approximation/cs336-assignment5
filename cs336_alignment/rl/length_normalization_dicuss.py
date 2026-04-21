import torch
from cs336_alignment.utils import masked_normalize
from cs336_alignment.rl.grpo import masked_mean

def main():
    ratio = torch.tensor([
        [1, 1, 1, 1, 1, 1, 1,],
        [1, 1, 1, 1, 1, 1, 1,],
    ], requires_grad=True, dtype=torch.float32)

    advs = torch.tensor([
        [2, 2, 2, 2, 2, 2, 2,],
        [2, 2, 2, 2, 2, 2, 2,],
    ])

    masks = torch.tensor([
        # generation 1: 4 tokens
        [1, 1, 1, 1, 0, 0, 0,],
        # generation 2: 7 tokens
        [1, 1, 1, 1, 1, 1, 1,],
    ])

    # Normalize with each approach
    max_gen_len = 7
    # 除以实际response长度
    masked_mean_result = masked_mean(ratio * advs, masks, dim=1)
    # 除以最大长度
    masked_normalize_result = masked_normalize(
        ratio * advs, masks, dim=1, normalize_constant=max_gen_len)
    print("masked_mean", masked_mean_result)
    print("masked_normalize", masked_normalize_result)

    masked_mean_result.mean().backward()
    print("ratio.grad", ratio.grad)
    ratio.grad.zero_()

    masked_normalize_result.mean().backward()
    print("ratio.grad", ratio.grad)

if __name__ == "__main__":
    main()