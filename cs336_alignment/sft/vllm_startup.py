from unittest.mock import patch

import torch
from transformers.modeling_utils import PreTrainedModel
from vllm import LLM
from vllm.model_executor import set_random_seed as vllm_set_random_seed

def init_vllm(model_id: str, device: str, seed: int, gpu_memory_utilization: float = 0.85):
    """
    启动推理进程，这里我们使用 vLLM 在一个与 policy 分开的 GPU 上加载模型。
    """
    vllm_set_random_seed(seed)
    
    # 来自 TRL 的 Monkeypatch：
    # 修补 vLLM 以确保我们可以：
    # (1) 将 vLLM 模型放在期望的设备上（world_size_patch）
    # (2) 避免运行一个不为我们的设置设计的测试（profiling_patch）
    world_size_patch = patch("torch.distributed.get_world_size", return_value=1)
    profiling_patch = patch(
        "vllm.worker.worker.Worker._assert_memory_footprint_increased_during_profiling",
        return_value=None
    )
    with world_size_patch, profiling_patch:
        return LLM(
            model=model_id,
            device=device,
            dtype=torch.bfloat16,
            enable_prefix_caching=True,
            gpu_memory_utilization=gpu_memory_utilization,
        )

def load_policy_into_vllm_instance(policy: PreTrainedModel, llm: LLM):
    """
    从 https://github.com/huggingface/trl/blob/... 复制
    """
    state_dict = policy.state_dict()
    llm_model = llm.llm_engine.model_executor.driver_worker.model_runner.model
    llm_model.load_weights(state_dict.items())