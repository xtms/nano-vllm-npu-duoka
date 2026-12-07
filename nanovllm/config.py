import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    device_type: str = "cuda"
    memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    device_ids: list[int] | None = None
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        assert self.device_type in ("cuda", "npu")
        if self.device_ids is None:
            # Default: use physical devices 0..tp-1 in rank order.
            self.device_ids = list(range(self.tensor_parallel_size))
        else:
            assert len(self.device_ids) == self.tensor_parallel_size, (
                f"device_ids {self.device_ids} must have length equal to "
                f"tensor_parallel_size={self.tensor_parallel_size}"
            )
            assert len(set(self.device_ids)) == len(self.device_ids), (
                f"device_ids must be unique, got {self.device_ids}"
            )
            assert all(d >= 0 for d in self.device_ids), (
                f"device_ids must be non-negative, got {self.device_ids}"
            )
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
