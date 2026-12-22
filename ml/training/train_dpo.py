"""Windows + CUDA native LoRA DPO preference trainer (peft + trl.DPOTrainer).

Starts from the active SFT LoRA adapter (or fresh LoRA on base model) and runs
reference-free PEFT DPO (``ref_model=None``) so ``trl`` toggles/copies only tiny
LoRA adapter weights instead of loading a second copy of the base model in VRAM.
Automatically falls back from ``bf16`` to ``fp16`` on CUDA devices with compute
capability < 8.0 and always loads with ``use_kernels=False`` on Windows.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import shutil
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

from ml.training.train_sft import (
    build_lora_config,
    find_repo_root,
    read_jsonl,
    resolve_path,
)

logger = logging.getLogger(__name__)


def load_dpo_config(config_path: Path) -> dict[str, Any]:
    """Load YAML DPO training config."""
    with Path(config_path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise TypeError(f"Expected YAML mapping in {config_path}")
    return data


def format_dpo_preference_rows(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    enable_thinking: bool = False,
) -> list[dict[str, str]]:
    """Convert exported DPO rows into exact ``prompt`` / ``chosen`` / ``rejected`` strings."""
    formatted: list[dict[str, str]] = []
    for row in rows:
        chosen = str(row.get("chosen", "")).strip()
        rejected = str(row.get("rejected", "")).strip()
        if not chosen or not rejected or chosen == rejected:
            continue

        if "prompt" in row and isinstance(row["prompt"], str) and row["prompt"].strip():
            prompt_text = row["prompt"]
        else:
            prompt_msgs = row.get("prompt_messages")
            if not isinstance(prompt_msgs, list) or not prompt_msgs:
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
                "chosen": chosen,
                "rejected": rejected,
            }
        )
    return formatted


def train_dpo(
    config: Mapping[str, Any],
    repo_root: Path | None = None,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_steps_override: int | None = None,
    epochs_override: float | None = None,
    output_dir_override: Path | None = None,
    base_adapter_path: Path | None = None,
    batch_size_override: int | None = None,
    grad_accum_override: int | None = None,
    grad_ckpt_override: bool | None = None,
) -> dict[str, Any]:
    """Execute LoRA DPO preference tuning and save the cleaned adapter + train_meta.json."""
    root = repo_root or find_repo_root()
    base_model = str(config.get("base_model", "Qwen/Qwen3-0.6B"))
    checkpoint_name = str(config.get("checkpoint_name", "qwen3-0.6b-dpo-v2"))
    training_type = str(config.get("training_type", "dpo"))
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
        raise FileNotFoundError(f"DPO training dataset not found: {train_file}")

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
                "training GEMMs; falling back to fp16 mixed precision for DPO.",
                cc_major,
                cc_minor,
            )
            use_fp16 = True
        elif requested_fp16:
            use_fp16 = True

    model_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)

    logger.info(
        "Starting LoRA DPO '%s' (base=%s, cuda=%s, dtype=%s)",
        checkpoint_name,
        base_model,
        use_cuda,
        model_dtype,
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    raw_train = read_jsonl(train_file)
    if max_train_samples is not None and max_train_samples > 0:
        raw_train = raw_train[:max_train_samples]
    train_pairs = format_dpo_preference_rows(
        raw_train, tokenizer, enable_thinking=enable_thinking
    )
    if not train_pairs:
        raise ValueError(f"No valid DPO preference pairs parsed from {train_file}")
    train_dataset = Dataset.from_list(train_pairs)

    eval_dataset: Dataset | None = None
    if val_file is not None and val_file.exists():
        raw_val = read_jsonl(val_file)
        if max_val_samples is not None and max_val_samples > 0:
            raw_val = raw_val[:max_val_samples]
        val_pairs = format_dpo_preference_rows(
            raw_val, tokenizer, enable_thinking=enable_thinking
        )
        if val_pairs:
            eval_dataset = Dataset.from_list(val_pairs)

    logger.info(
        "Prepared DPO preference datasets: train=%d, eval=%d",
        len(train_dataset),
        len(eval_dataset) if eval_dataset is not None else 0,
    )

    load_kwargs: dict[str, Any] = {
        "dtype": model_dtype,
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

    peft_config: LoraConfig | None
    if resolved_base_adapter is not None:
        logger.info("Initializing DPO from SFT LoRA adapter: %s", resolved_base_adapter)
        model = PeftModel.from_pretrained(
            model,
            str(resolved_base_adapter),
            is_trainable=True,
            # Keep trainable LoRA weights in fp32 for GradScaler under fp16 mixed precision
            autocast_adapter_dtype=True,
        )
        peft_config = None
    else:
        peft_config = build_lora_config(lora_cfg)

    num_epochs = (
        float(epochs_override)
        if epochs_override is not None
        else float(train_cfg.get("num_train_epochs", 1.0))
    )
    max_steps = (
        int(max_steps_override)
        if max_steps_override is not None
        else int(train_cfg.get("max_steps", -1))
    )
    per_device_bs = (
        int(batch_size_override)
        if batch_size_override is not None
        else int(train_cfg.get("per_device_train_batch_size", 1))
    )
    grad_accum = (
        int(grad_accum_override)
        if grad_accum_override is not None
        else int(train_cfg.get("gradient_accumulation_steps", 8))
    )
    warmup_ratio = float(train_cfg.get("warmup_ratio", 0.10))
    est_total_steps = (
        max_steps
        if max_steps > 0
        else max(1, int((len(train_dataset) * num_epochs) / max(1, per_device_bs * grad_accum)))
    )
    warmup_steps = max(0, round(est_total_steps * warmup_ratio))

    dpo_args = DPOConfig(
        output_dir=str(output_dir / "_trainer_runs"),
        beta=float(train_cfg.get("beta", 0.1)),
        loss_type=str(train_cfg.get("loss_type", "sigmoid")),
        num_train_epochs=num_epochs,
        max_steps=max_steps,
        per_device_train_batch_size=per_device_bs,
        per_device_eval_batch_size=int(train_cfg.get("per_device_eval_batch_size", 1)),
        gradient_accumulation_steps=grad_accum,
        learning_rate=float(train_cfg.get("learning_rate", 5.0e-5)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        warmup_steps=warmup_steps,
        lr_scheduler_type=str(train_cfg.get("lr_scheduler_type", "cosine")),
        max_length=int(train_cfg.get("max_length", 640)),
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=grad_ckpt,
        gradient_checkpointing_kwargs={"use_reentrant": False} if grad_ckpt else None,
        logging_steps=int(train_cfg.get("logging_steps", 5)),
        eval_strategy="no",
        save_strategy="no",
        optim=str(train_cfg.get("optim", "adamw_torch")),
        dataloader_num_workers=int(train_cfg.get("dataloader_num_workers", 0)),
        seed=int(train_cfg.get("seed", 42)),
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    t0 = time.perf_counter()
    train_result = trainer.train()
    duration_sec = time.perf_counter() - t0

    eval_metrics: dict[str, Any] = {}
    if eval_dataset is not None and len(eval_dataset) > 0:
        try:
            eval_metrics = {
                k: float(v) if isinstance(v, (int, float)) else v
                for k, v in trainer.evaluate().items()
            }
        except (RuntimeError, ValueError, KeyError) as exc:
            logger.warning("Skipping DPO eval step due to error: %s", exc)

    # Remove TRL's temporary "ref" adapter copy before saving so output_dir has a clean single adapter
    peft_model = trainer.model
    if (
        hasattr(peft_model, "peft_config")
        and isinstance(peft_model.peft_config, dict)
        and "ref" in peft_model.peft_config
    ):
        try:
            peft_model.set_adapter("default")
            peft_model.delete_adapter("ref")
        except (RuntimeError, ValueError, KeyError, AttributeError) as exc:
            logger.warning("Could not prune temporary 'ref' adapter cleanly: %s", exc)

    peft_model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    trainer_tmp = output_dir / "_trainer_runs"
    if trainer_tmp.exists():
        shutil.rmtree(trainer_tmp, ignore_errors=True)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 1) if use_cuda else 0.0
    )

    summary = {
        "checkpoint_name": checkpoint_name,
        "base_model": base_model,
        "base_adapter_path": str(resolved_base_adapter) if resolved_base_adapter else None,
        "training_type": training_type,
        "adapter_path": str(output_dir),
        "train_file": str(train_file),
        "val_file": str(val_file) if val_file else None,
        "train_samples": len(train_dataset),
        "eval_samples": len(eval_dataset) if eval_dataset is not None else 0,
        "beta": float(train_cfg.get("beta", 0.1)),
        "global_step": int(train_result.global_step),
        "training_loss": round(float(train_result.training_loss), 6),
        "eval_metrics": eval_metrics,
        "duration_sec": round(duration_sec, 2),
        "peak_vram_mb": peak_vram_mb,
        "created_at": datetime.now(UTC).isoformat(),
    }

    (output_dir / "train_meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Saved DPO LoRA adapter to %s (loss=%.4f, steps=%d, %.1fs, peak_vram=%.1f MB)",
        output_dir,
        summary["training_loss"],
        summary["global_step"],
        summary["duration_sec"],
        summary["peak_vram_mb"],
    )

    del trainer
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a Qwen3 LoRA DPO trading checkpoint.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("ml/configs/qwen3_0.6b_dpo.yaml"),
        help="Path to YAML DPO training configuration",
    )
    parser.add_argument("--base-adapter", type=Path, default=None)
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
        alt = find_repo_root() / "ml" / cfg_path
        if alt.exists():
            cfg_path = alt

    config = load_dpo_config(cfg_path)
    summary = train_dpo(
        config=config,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        max_steps_override=args.max_steps,
        epochs_override=args.epochs,
        output_dir_override=args.output_dir,
        base_adapter_path=args.base_adapter,
        batch_size_override=args.batch_size,
        grad_accum_override=args.grad_accum,
        grad_ckpt_override=False if args.no_grad_ckpt else None,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
