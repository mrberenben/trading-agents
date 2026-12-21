"""CUDA smoke-check verifying GPU access and Qwen/Qwen3-0.6B bf16 token generation."""

from __future__ import annotations

import argparse
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL_ID = "Qwen/Qwen3-0.6B"


def run_cuda_smoke_check(model_id: str = DEFAULT_MODEL_ID, max_new_tokens: int = 1) -> str:
    """Verify CUDA availability, load model in bf16, and generate at least 1 valid token."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. PyTorch cannot access an NVIDIA GPU.")

    device_idx = torch.cuda.current_device()
    gpu_name = torch.cuda.get_device_name(device_idx)
    props = torch.cuda.get_device_properties(device_idx)
    vram_gb = props.total_memory / (1024**3)

    print(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")
    print(f"GPU[{device_idx}]: {gpu_name} ({vram_gb:.2f} GiB VRAM)")

    dtype = torch.bfloat16
    print(f"Loading tokenizer & model '{model_id}' in {dtype}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        device_map="cuda",
        use_kernels=False,
    )
    model.eval()

    messages = [{"role": "user", "content": 'Respond with JSON: {"action": "HOLD"}'}]
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    prompt_len = inputs["input_ids"].shape[1]
    new_token_ids = output_ids[0, prompt_len:]
    if new_token_ids.numel() < 1:
        raise RuntimeError("Model generated 0 tokens.")

    decoded = tokenizer.decode(new_token_ids, skip_special_tokens=False)
    print(f"Generated {new_token_ids.numel()} token(s) {new_token_ids.tolist()}: {decoded!r}")
    return decoded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify CUDA + Qwen3-0.6B bf16 inference.")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="HuggingFace model ID or path")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=1,
        help="Number of tokens to generate for the smoke test",
    )
    args = parser.parse_args(argv)
    run_cuda_smoke_check(model_id=args.model, max_new_tokens=args.max_new_tokens)
    return 0


if __name__ == "__main__":
    sys.exit(main())
