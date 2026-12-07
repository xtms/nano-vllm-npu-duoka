<p align="center">
<img width="300" src="assets/logo.png">
</p>

<p align="center">
<a href="https://trendshift.io/repositories/15323" target="_blank"><img src="https://trendshift.io/api/badge/repositories/15323" alt="GeeeekExplorer%2Fnano-vllm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

# Nano-vLLM

A lightweight vLLM implementation built from scratch.

## Key Features

* 🚀 **Fast offline inference** - Comparable inference speeds to vLLM
* 📖 **Readable codebase** - Clean implementation in ~ 1,900 lines of Python code
* ⚡ **Optimization Suite** - Prefix caching, Tensor Parallelism, Torch compilation, CUDA graph, etc.
* 🧠 **NPU (Ascend) support** - Run on Huawei Ascend NPUs via `device_type="npu"` (uses `torch-npu`, HCCL for tensor parallel, eager mode fallback)
* 🔌 **No hard flash-attn dependency** - Falls back to pure PyTorch SDPA when flash-attn is unavailable (e.g. on NPU)
* 🌐 **OpenAI-compatible API server** - Serve `/v1/completions` and `/v1/chat/completions` with a built-in FastAPI server

## Installation

```bash
pip install git+https://github.com/GeeeekExplorer/nano-vllm.git
```

Optional device-specific dependencies:

```bash
# CUDA: Triton + flash-attn kernels
pip install "nano-vllm[cuda] @ git+https://github.com/GeeeekExplorer/nano-vllm.git"

# Ascend NPU: torch-npu
pip install "nano-vllm[npu] @ git+https://github.com/GeeeekExplorer/nano-vllm.git"
```

## Model Download

To download the model weights manually, use the following command:
```bash
huggingface-cli download --resume-download Qwen/Qwen3-0.6B \
  --local-dir ~/huggingface/Qwen3-0.6B/ \
  --local-dir-use-symlinks False
```

## Quick Start (CUDA)

See `example.py` for usage. The API mirrors vLLM's interface with minor differences in the `LLM.generate` method:
```python
from nanovllm import LLM, SamplingParams
llm = LLM("/YOUR/MODEL/PATH", enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = ["Hello, Nano-vLLM."]
outputs = llm.generate(prompts, sampling_params)
outputs[0]["text"]
```

## NPU (Ascend) Usage

Run offline inference on Huawei Ascend NPUs with `device_type="npu"` (see `example_npu.py`):

```python
from nanovllm import LLM, SamplingParams
llm = LLM(
    "/YOUR/MODEL/PATH",
    device_type="npu",          # "cuda" (default) or "npu"
    memory_utilization=0.9,     # fraction of device memory for the KV cache
    tensor_parallel_size=2,
    device_ids=[3, 7],          # physical NPU ids, one per TP rank; default 0..tp-1
    enforce_eager=True,
)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
outputs = llm.generate(["introduce yourself"], sampling_params)
outputs[0]["text"]
```

Notes on NPU:

- `device_type` selects the backend; the distributed backend is picked automatically (`nccl` ↔ `hccl`).
- `device_ids` lets you choose the physical devices per TP rank (comma-separated string like `"3,7"` also works); it defaults to `0..tp-1` in rank order and must have exactly one id per rank.
- `torch.compile` and CUDA graph capture are automatically disabled on NPU (eager mode), since the Triton inductor is not yet stable there.
- When flash-attn cannot be imported, attention falls back to pure PyTorch `scaled_dot_product_attention` (with GQA expansion), so no special kernel is required.
- `memory_utilization` replaces the old `gpu_memory_utilization` argument.

For a ready-to-run setup, `bash run_npu_example.sh` starts the API server and `bash run_npu_bench.sh` runs the NPU benchmark, both wiring up the Ascend environment variables.

## API Server

Launch the built-in OpenAI-compatible server (`nanovllm/v1/run_api_server.py`, default device type: NPU):

```bash
python nanovllm/v1/run_api_server.py \
    --model /YOUR/MODEL/PATH \
    --port 8006 \
    --device-type npu \
    --tensor-parallel-size 2 \
    --device-ids 3,7
```

Endpoints:

- `GET /health` — liveness probe
- `GET /v1/models` — list served models
- `POST /v1/completions` — text completion
- `POST /v1/chat/completions` — chat completion

Alternatively, `bash run_npu_example.sh` boots the server with a sensible set of defaults.

## Benchmark

See `bench.py` for benchmark.

**Test Configuration:**
- Hardware: RTX 4070 Laptop (8GB)
- Model: Qwen3-0.6B
- Total Requests: 256 sequences
- Input Length: Randomly sampled between 100–1024 tokens
- Output Length: Randomly sampled between 100–1024 tokens

**Performance Results:**
| Inference Engine | Output Tokens | Time (s) | Throughput (tokens/s) |
|----------------|-------------|----------|-----------------------|
| vLLM           | 133,966     | 98.37    | 1361.84               |
| Nano-vLLM      | 133,966     | 93.41    | 1434.13               |


## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=GeeeekExplorer/nano-vllm&type=Date)](https://www.star-history.com/#GeeeekExplorer/nano-vllm&Date)
