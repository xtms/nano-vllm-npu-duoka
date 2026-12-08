# nano-vllm 代码分析

> 分析时间：2026-12-04
> 修订时间：2026-12-07（NPU 适配已提交并推送至 xtms/nano-vllm-npu-duoka）
> 范围：全部 23 个 Python 文件（1926 行）+ 脚本 + git 历史

## 项目定位

**nano-vllm** — 一个从零实现的轻量级 vLLM，核心是可读的推理引擎，宣称离线推理速度可媲美 vLLM。当前仓库是**上游主分支 + NPU（昇腾）适配改动（commit d119239，已推送至 xtms/nano-vllm-npu-duoka）**。NPU 适配是相对上游最有信息量的部分。

## 总体架构与数据流

```
LLM (nanovllm/llm.py)
 └─ LLMEngine (engine/llm_engine.py)        # 主进程：scheduler + 调度循环
     ├─ Scheduler (engine/scheduler.py)      # 调度 + 分块预填 + 抢占
     │   └─ BlockManager (engine/block_manager.py)  # Paged KVCache + 前缀缓存(xxhash)
     └─ ModelRunner (engine/model_runner.py) # 推理执行，TP>1 时 fork 出 rank1..N 子进程
         └─ Qwen3ForCausalLM (models/qwen3.py)
```

单次生成流程：`add_request` → scheduler 把序列放入 waiting 队列 → `step()` 循环：
1. `schedule()` 决定这批是 prefill 还是 decode（含分块预填、前缀缓存命中、无块时抢占）
2. `ModelRunner.run()` 准备 input_ids/positions/slot_mapping/block_tables，前向 + 采样
3. `postprocess()` 写回 token、更新 hash、回收完成的序列

## 核心机制亮点

- **PagedAttention KVCache**：block_size=256，KV cache 由 `allocate_kv_cache` 按显存公式一次性分配 `[2, layers, blocks, 256, kv_heads, head_dim]`
- **前缀缓存**：BlockManager 用 xxhash 对块做链式哈希（`compute_hash(token_ids, prefix_hash)`），命中则共享块、`ref_count` 计数，支持增量预填
- **分块预填（chunked prefill）**：scheduler 里 `num_scheduled_tokens` 控制每步 token 数，前缀命中时只算增量
- **张量并行**：`QKVParallelLinear`/`MergedColumnParallelLinear`/`RowParallelLinear` + `VocabParallelEmbedding`，自定义 `weight_loader` 按 shard 切权重；rank>0 的进程通过 `SharedMemory + pickle` 每步接收序列并执行，rank0 用 `dist.gather` 汇总 logits
- **CUDA Graph**：decode 阶段按 `graph_bs=[1,2,4,8,16,32,...512]` 阶梯捕获，`run_model` 选最小不小于 batch 的图，buffer 复用
- **采样**：Gumbel-max（指数扰动 + argmax），所以刻意禁止 `temperature=0`（`sampling_params.py:11`）

## NPU 适配改动（已提交，commit d119239）

首次分析时这批改动尚未提交；2026-12-07 已整体提交（18 个文件，+1013/−114）并推送至 xtms 仓库，同时更新了 README、pyproject.toml，并把 `torch_compile_debug/` 加入 `.gitignore`。改动方向很清晰：

| 文件 | 改动内容 |
|---|---|
| `config.py` | `gpu_memory_utilization` → `memory_utilization`，新增 `device_type ∈ {cuda, npu}`、`device_ids`（每 TP rank 指定物理卡） |
| `utils/device.py` | **新增**：把所有 `torch.cuda.*` 封装成按 device_type 分发的抽象层（nccl/hccl、`make_device`、`mem_get_info`…） |
| `utils/compile.py` | **新增**：`optional_compile` 装饰器——NPU 环境（检测到 `torch_npu`）下把 `torch.compile` 降级为 no-op，避免 Triton inductor 不稳定 |
| `layers/attention.py` | **改动最大（+229 行）**：flash-attn import 失败时回退到纯 PyTorch SDPA；`store_kvcache` 用 mask + advanced indexing 写入，`_gather_kv_from_cache` 逐块 gather，prefill/decode 各有一套 SDPA 路径，含 GQA repeat |
| `engine/model_runner.py` | 所有 `.cuda()` → `.to(self.device)`，先 set_device 再 init 进程组（避免 TP 通信落到错误物理卡），图捕获改经 `is_graph_available`（NPU 返回 False，走 eager） |
| `v1/run_api_server.py` | **新增**：FastAPI 服务，`/v1/completions`、`/v1/chat/completions`、`/health`、`/v1/models`（OpenAI 风格） |
| `pyproject.toml` | 新增 `[project.optional-dependencies]`：`cuda`（triton + flash-attn）、`npu`（torch-npu） |
| `README.md` | 新增 NPU 用法、API server、安装 extras 章节；行数声明更新为 ~1,900 |
| 脚本 | **新增** `run_npu_bench.sh` / `run_npu_example.sh`（Ascend 环境变量），`example_npu.py` |

## 值得注意的问题点

### 正确性/健壮性风险

1. **共享内存固定 1MB**（`model_runner.py:71`，`size=2**20`）：TP>1 时每个 step 把整个 `seqs` 列表 pickle 进 shm。大批量 prefill（如 256 seqs × 1024 tokens）pickle 后很可能超过 1MB，触发 `BufferError`。这是最可能在实际 TP 运行时炸掉的地方。
2. **固定 master addr `tcp://localhost:2333`**：同机多个 TP 实例会端口冲突；且 TP 只支持单机多卡。
3. **`torch_compile_debug/` 目录残留在仓库根目录**（两次 torch.compile 的产物）。**已解决**：commit d119239 已将其加入 `.gitignore`（`.gitignore:165`），未进入提交。

### NPU 回退路径的性能

`_gather_kv_from_cache` 是逐块 Python 循环、`_sdpa_decode`/`_sdpa_prefill` 逐 batch/逐 seq 循环 + 每次分配 `[batch, max_seqlen, heads, dim]` 的 zeros。每层每 decode step 都重建，是正确性优先、性能较差的热点——这正是 NPU 上吞吐上不去的瓶颈所在。

### 工程层面

- API server 的 endpoint 是 `async def` 但内部同步调用 `llm.generate`，会阻塞事件循环，多并发请求只能排队；且无 streaming。
- README 行数声明已由 ~1200 更新为 ~1,900，与当前包实际 1,926 行基本吻合（核心引擎约 1,721 行，含 v1/run_api_server.py 共 1,926 行）。
- `SamplingParams` 用断言禁止 greedy（`temperature=0`），是设计取舍但文档没提。
- `prepare_decode` 的 position/slot 语义自洽（`len(seq)` 已含已生成 token），这点已核对过，不是 bug，只是和 vLLM 的 `cache_seqlens` 约定不同，容易看走眼。

## 小结

整体代码质量不错：scheduler 的分块预填 + 前缀缓存 + TP + CUDA Graph 的编排清晰，weight_loader 体系统一。NPU 适配属于"能跑起来、正确性优先"的阶段（SDPA fallback 慢、无 graph、torch.compile 禁用），已于 2026-12-07 提交推送、暂未改动。下一步如果要做性能，重点应该放在 SDPA fallback 的向量化和 1MB shm 的容量问题上。
