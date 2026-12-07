import argparse
import os
from nanovllm import LLM, SamplingParams
from nanovllm.utils.device import parse_device_ids
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description="nano-vllm NPU inference example")
    parser.add_argument("--model", type=str, required=True,
                        help="Path to the model directory")
    parser.add_argument("--device-type", type=str, default="npu",
                        choices=["cuda", "npu"],
                        help="Device type (default: npu)")
    parser.add_argument("--memory-utilization", type=float, default=0.9,
                        help="Fraction of device memory for KV cache (default: 0.9)")
    parser.add_argument("--tensor-parallel-size", type=int, default=1,
                        help="Tensor parallelism degree (default: 1)")
    parser.add_argument("--device-ids", type=str, default=None,
                        help="Comma-separated physical device ids, one per TP rank, "
                             "e.g. '0,2,3'. Default: 0..tp-1 in rank order.")
    parser.add_argument("--enforce-eager", action="store_true", default=False,
                        help="Disable graph capture")
    parser.add_argument("--max-tokens", type=int, default=256,
                        help="Maximum number of tokens to generate (default: 256)")
    parser.add_argument("--temperature", type=float, default=0.6,
                        help="Sampling temperature (default: 0.6)")
    parser.add_argument("--max-model-len", type=int, default=4096,
                        help="Maximum model context length (default: 4096)")

    args = parser.parse_args()
    # 与 run_api_server.py 一致：空串 -> None，走 Config 默认 [0..tp-1]；
    # 若直接传 []，Config 的 len(device_ids)==tp 断言会失败。
    device_ids = parse_device_ids(args.device_ids) or None

    print(f"Loading model from {args.model}...")
    print(f"  device_type:         {args.device_type}")
    print(f"  memory_utilization:  {args.memory_utilization}")
    print(f"  tensor_parallel_size:{args.tensor_parallel_size}")
    print(f"  device_ids:          {device_ids or list(range(args.tensor_parallel_size))}")
    print(f"  enforce_eager:       {args.enforce_eager}")
    print(f"  max_model_len:       {args.max_model_len}")

    llm = LLM(
        args.model,
        device_type=args.device_type,
        memory_utilization=args.memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        device_ids=device_ids,
        enforce_eager=args.enforce_eager,
        max_model_len=args.max_model_len,
    )
    print("Model loaded successfully!")

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    sampling_params = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    prompts = [
        "introduce yourself",
        "list all prime numbers within 100",
    ]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]

    outputs = llm.generate(prompts, sampling_params)

    for prompt, output in zip(prompts, outputs):
        print()
        print(f"Prompt: {prompt!r}")
        print(f"Completion: {output['text']!r}")


if __name__ == "__main__":
    main()
