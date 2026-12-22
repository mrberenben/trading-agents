"""Windows + CUDA native LoRA SFT trainer for trading LLMs (peft + trl).

Loads the configured base model in ``torch.bfloat16`` with ``use_kernels=False``
(Windows + transformers>=5 compatibility), applies LoRA via ``peft``, and trains
exclusively on assistant JSON completions via ``trl.SFTTrainer``.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, PeftModel, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

logger = logging.getLogger(__name__)

DEFAULT_LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def find_repo_root(start: Path | None = None) -> Path:
    """Resolve the repository root containing `ml/` and `docs/`."""
    candidate = (start or Path(__file__)).resolve()
    for parent in [candidate, *candidate.parents]:
        if (parent / "ml").is_dir() and (parent / "AGENTS.md").is_file():
            return parent
    return Path.cwd()


def resolve_path(raw: str | Path, base_dir: Path) -> Path:
    """Resolve a possibly relative path against ``base_dir``."""
    p = Path(raw)
    if p.is_absolute():
        return p
    return (base_dir / p).resolve()


def load_sft_config(config_path: Path) -> dict[str, Any]:
    """Load YAML SFT training config."""
    with Path(config_path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise TypeError(f"Expected YAML mapping in {config_path}")
    return data


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts."""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def format_prompt_completion_rows(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    enable_thinking: bool = False,
) -> list[dict[str, str]]:
    """Convert ChatML ``messages`` rows into exact ``prompt`` + ``completion`` pairs.

    Matches ``Qwen3TradingModel._format_prompt(..., enable_thinking=enable_thinking)``
    character-for-character so training prompts align identically with live inference.
    """
    formatted: list[dict[str, str]] = []
    for row in rows:
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            continue
        if messages[-1].get("role") != "assistant":
            continue

        prompt_msgs = messages[:-1]
        assistant_content = str(messages[-1].get("content", "")).strip()
        if not assistant_content:
            continue

        row_thinking = (
            bool(row["enable_thinking"]) if "enable_thinking" in row else enable_thinking
        )
        try:
            prompt_text = str(
                tokenizer.apply_chat_template(
                    prompt_msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=row_thinking,
                )
            )
        except TypeError:
            prompt_text = str(
                tokenizer.apply_chat_template(
                    prompt_msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

        formatted.append(
            {
                "prompt": prompt_text,
                "completion": assistant_content,
            }
        )
    return formatted


def build_lora_config(lora_cfg: Mapping[str, Any]) -> LoraConfig:
    """Create a PEFT LoraConfig from YAML mapping."""
    return LoraConfig(
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("lora_alpha", 32)),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
        bias=str(lora_cfg.get("bias", "none")),
        target_modules=list(lora_cfg.get("target_modules", DEFAULT_LORA_TARGETS)),
        task_type=TaskType.CAUSAL_LM,
    )


def train_sft(
    config: Mapping[str, Any],
    repo_root: Path | None = None,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_steps_override: int | None = None,
    epochs_override: float | None = None,
    output_dir_override: Path | None = None,
    batch_size_override: int | None = None,
    grad_accum_override: int | None = None,
    grad_ckpt_override: bool | None = None,
    base_adapter_path: Path | None = None,
) -> dict[str, Any]:
    """Execute LoRA SFT training and persist the adapter + tokenizer + train_meta.json."""
    root = repo_root or find_repo_root()
    base_model = str(config.get("base_model", "Qwen/Qwen3-0.6B"))
    checkpoint_name = str(config.get("checkpoint_name", "qwen3-0.6b-sft-v1"))
    training_type = str(config.get("training_type", "sft"))
    enable_thinking = bool(config.get("enable_thinking", False))

    train_file = resolve_path(config["train_file"], root)
    val_file_raw = config.get("val_file")
    val_file = resolve_path(val_file_raw, root) if val_file_raw else None
    output_dir = (
        output_dir_override.resolve()
        if output_dir_override is not None
        else resolve_path(config["output_dir"], root)
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    train_cfg = dict(config.get("training", {}))
    lora_cfg = dict(config.get("lora", {}))

    if not train_file.exists():
        raise FileNotFoundError(f"Training dataset not found: {train_file}")

    use_cuda = torch.cuda.is_available()
    requested_bf16 = bool(train_cfg.get("bf16", True))
    requested_fp16 = bool(train_cfg.get("fp16", False))

    use_bf16 = False
    use_fp16 = False
    if use_cuda:
        cc_major, cc_minor = torch.cuda.get_device_capability()
        if requested_bf16 and cc_major >= 8:
            use_bf16 = True
        elif requested_bf16 and cc_major < 8:
            logger.warning(
                "CUDA device compute capability %d.%d (< 8.0) does not support native bf16 "
                "training GEMMs; automatically falling back to fp16 mixed precision.",
                cc_major,
                cc_minor,
            )
            use_fp16 = True
        elif requested_fp16:
            use_fp16 = True

    model_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)

    logger.info(
        "Starting LoRA SFT '%s' (base=%s, cuda=%s, dtype=%s)",
        checkpoint_name,
        base_model,
        use_cuda,
        model_dtype,
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    raw_train = read_jsonl(train_file)
    if max_train_samples is not None and max_train_samples > 0:
        raw_train = raw_train[:max_train_samples]
    train_pairs = format_prompt_completion_rows(
        raw_train, tokenizer, enable_thinking=enable_thinking
    )
    if not train_pairs:
        raise ValueError(f"No valid prompt/completion examples parsed from {train_file}")
    train_dataset = Dataset.from_list(train_pairs)

    eval_dataset: Dataset | None = None
    if val_file is not None and val_file.exists():
        raw_val = read_jsonl(val_file)
        if max_val_samples is not None and max_val_samples > 0:
            raw_val = raw_val[:max_val_samples]
        val_pairs = format_prompt_completion_rows(
            raw_val, tokenizer, enable_thinking=enable_thinking
        )
        if val_pairs:
            eval_dataset = Dataset.from_list(val_pairs)

    logger.info(
        "Prepared datasets: train=%d, eval=%d",
        len(train_dataset),
        len(eval_dataset) if eval_dataset is not None else 0,
    )

    load_kwargs: dict[str, Any] = {
        "dtype": model_dtype,
        # Mandatory on Windows + transformers>=5 so triton/liger are never imported
        "use_kernels": False,
    }
    if use_cuda:
        load_kwargs["device_map"] = "cuda"

    model = AutoModelForCausalLM.from_pretrained(base_model, **load_kwargs)
    grad_ckpt = (
        bool(grad_ckpt_override)
        if grad_ckpt_override is not None
        else bool(train_cfg.get("gradient_checkpointing", True))
    )
    if grad_ckpt:
        model.config.use_cache = False

    resolved_base_adapter: Path | None = None
    raw_base_adapter = base_adapter_path or config.get("base_adapter_path")
    if raw_base_adapter:
        candidate = resolve_path(raw_base_adapter, root)
        if candidate.exists() and (candidate / "adapter_config.json").is_file():
            resolved_base_adapter = candidate

    peft_config = build_lora_config(lora_cfg)
    trainer_peft_config: LoraConfig | None = peft_config
    if resolved_base_adapter is not None:
        logger.info("Continuing LoRA SFT from existing adapter: %s", resolved_base_adapter)
        model = PeftModel.from_pretrained(
            model,
            str(resolved_base_adapter),
            is_trainable=True,
        )
        trainer_peft_config = None

    num_epochs = (
        float(epochs_override)
        if epochs_override is not None
        else float(train_cfg.get("num_train_epochs", 2.0))
    )
    max_steps = (
        int(max_steps_override)
        if max_steps_override is not None
        else int(train_cfg.get("max_steps", -1))
    )
    eval_strategy = (
        str(train_cfg.get("eval_strategy", "epoch")) if eval_dataset is not None else "no"
    )
    save_strategy = str(train_cfg.get("save_strategy", "no"))
    # Avoid writing huge intermediate checkpoints if max_steps is short
    if max_steps > 0:
        save_strategy = "no"
        if eval_dataset is not None and eval_strategy == "epoch":
            eval_strategy = "no"

    warmup_ratio = float(train_cfg.get("warmup_ratio", 0.05))
    per_device_bs = (
        int(batch_size_override)
        if batch_size_override is not None
        else int(train_cfg.get("per_device_train_batch_size", 1))
    )
    grad_accum = (
        int(grad_accum_override)
        if grad_accum_override is not None
        else int(train_cfg.get("gradient_accumulation_steps", 16))
    )
    est_total_steps = (
        max_steps
        if max_steps > 0
        else max(1, int((len(train_dataset) * num_epochs) / max(1, per_device_bs * grad_accum)))
    )
    warmup_steps = max(0, round(est_total_steps * warmup_ratio))

    sft_args = SFTConfig(
        output_dir=str(output_dir / "_trainer_runs"),
        num_train_epochs=num_epochs,
        max_steps=max_steps,
        per_device_train_batch_size=per_device_bs,
        per_device_eval_batch_size=int(train_cfg.get("per_device_eval_batch_size", 1)),
        gradient_accumulation_steps=grad_accum,
        learning_rate=float(train_cfg.get("learning_rate", 2.0e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        warmup_steps=warmup_steps,
        lr_scheduler_type=str(train_cfg.get("lr_scheduler_type", "cosine")),
        max_length=int(train_cfg.get("max_length", 640)),
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=grad_ckpt,
        gradient_checkpointing_kwargs={"use_reentrant": False} if grad_ckpt else None,
        completion_only_loss=bool(train_cfg.get("completion_only_loss", True)),
        packing=bool(train_cfg.get("packing", False)),
        logging_steps=int(train_cfg.get("logging_steps", 10)),
        eval_strategy=eval_strategy,
        save_strategy=save_strategy,
        save_total_limit=int(train_cfg.get("save_total_limit", 2)),
        optim=str(train_cfg.get("optim", "adamw_torch")),
        dataloader_num_workers=int(train_cfg.get("dataloader_num_workers", 0)),
        seed=int(train_cfg.get("seed", 42)),
        report_to="none",
        remove_unused_columns=True,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=trainer_peft_config,
    )

    t0 = time.perf_counter()
    train_result = trainer.train()
    duration_sec = time.perf_counter() - t0

    eval_metrics: dict[str, Any] = {}
    if eval_dataset is not None:
        eval_metrics = {
            k: float(v) if isinstance(v, (int, float)) else v
            for k, v in trainer.evaluate().items()
        }

    # Save LoRA adapter weights + tokenizer directly in output_dir (adapter_config.json at root)
    trainer.model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # Clean up temporary trainer checkpoint directory to save disk space
    trainer_tmp = output_dir / "_trainer_runs"
    if trainer_tmp.exists():
        import shutil

        shutil.rmtree(trainer_tmp, ignore_errors=True)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 1) if use_cuda else 0.0
    )

    summary = {
        "checkpoint_name": checkpoint_name,
        "base_model": base_model,
        "training_type": training_type,
        "adapter_path": str(output_dir),
        "train_file": str(train_file),
        "val_file": str(val_file) if val_file else None,
        "train_samples": len(train_dataset),
        "eval_samples": len(eval_dataset) if eval_dataset is not None else 0,
        "global_step": int(train_result.global_step),
        "training_loss": round(float(train_result.training_loss), 6),
        "eval_metrics": eval_metrics,
        "duration_sec": round(duration_sec, 2),
        "peak_vram_mb": peak_vram_mb,
        "lora": {
            "r": peft_config.r,
            "lora_alpha": peft_config.lora_alpha,
            "lora_dropout": peft_config.lora_dropout,
            "target_modules": sorted(peft_config.target_modules)
            if isinstance(peft_config.target_modules, set)
            else list(peft_config.target_modules or []),
        },
        "created_at": datetime.now(UTC).isoformat(),
    }

    meta_path = output_dir / "train_meta.json"
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Saved LoRA adapter to %s (loss=%.4f, steps=%d, %.1fs, peak_vram=%.1f MB)",
        output_dir,
        summary["training_loss"],
        summary["global_step"],
        summary["duration_sec"],
        summary["peak_vram_mb"],
    )

    # Release GPU memory cleanly
    del trainer
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a Qwen3 LoRA SFT trading checkpoint.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("ml/configs/qwen3_0.6b_sft.yaml"),
        help="Path to YAML training configuration",
    )
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg_path = args.config
    if not cfg_path.exists():
        # Allow running from inside ml/ with `--config configs/qwen3_0.6b_sft.yaml`
        alt = find_repo_root() / "ml" / cfg_path
        if alt.exists():
            cfg_path = alt

    config = load_sft_config(cfg_path)
    summary = train_sft(
        config=config,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        max_steps_override=args.max_steps,
        epochs_override=args.epochs,
        output_dir_override=args.output_dir,
        batch_size_override=args.batch_size,
        grad_accum_override=args.grad_accum,
        grad_ckpt_override=False if args.no_grad_ckpt else None,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
