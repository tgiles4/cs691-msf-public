#!/usr/bin/env python3
"""
Train a model for student code feedback using MSF (Model-Supervised Feedback).

This script trains a model that generates instructor-style feedback for programming assignments.
"""

import argparse
import os
import sys
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          TrainingArguments, set_seed)

from msf.model_utils import archive_datasets
from msf.msf_data_collator import MSFDataCollator
from msf.msf_data_utils import create_msf_datasets
from msf.msf_trainer import MSFTrainer


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train feedback model with MSF")

    # Model arguments
    parser.add_argument("--model_name", type=str, default="meta-llama/Llama-3.2-3B",
                       help="Model name or path (e.g., meta-llama/Llama-3.2-3B)")
    parser.add_argument("--cache_dir", type=str, default=None,
                       help="Cache directory for models")
    parser.add_argument("--adapter_type", type=str, default="lora",
                       choices=["lora", "full"],
                       help="Adapter type: lora or full fine-tuning")

    # Data arguments
    parser.add_argument("--dataset_path", type=str, required=True,
                       help="Path to dataset file (Parquet, Arrow, or JSONL)")
    parser.add_argument("--eval_dataset_path", type=str, default=None,
                       help="Path to evaluation dataset file (optional)")
    parser.add_argument("--curriculum_fields", type=str, default="E,T,A,R",
                       help="Comma-separated curriculum fields (E,T,A,R)")
    parser.add_argument("--mask_curriculum_loss", action="store_true",
                       help="Mask curriculum tokens from loss computation")
    parser.add_argument("--tokenizer_max_len", type=int, default=16384,
                       help="Maximum tokenizer sequence length (Mistral-7B supports up to 32k, but memory scales quadratically)")
    parser.add_argument("--pre_tokenized", action="store_true",
                       help="Dataset is already pre-tokenized (use tokenize_corpus.py to create)")

    # Training arguments
    parser.add_argument("--output_dir", type=str, required=True,
                       help="Output directory for checkpoints")
    parser.add_argument("--num_epochs", type=float, default=3.0,
                       help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                       help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=4,
                       help="Per device batch size")
    parser.add_argument("--grad_accum_steps", type=int, default=16,
                       help="Gradient accumulation steps")
    parser.add_argument("--precision", type=str, default="bf16",
                       choices=["bf16", "fp16", "fp32"],
                       help="Training precision")
    parser.add_argument("--eval_every", type=int, default=250,
                       help="Evaluate every N steps")
    parser.add_argument("--save_every", type=int, default=500,
                       help="Save checkpoint every N steps")
    parser.add_argument("--warmup_steps", type=int, default=100,
                       help="Warmup steps")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                       help="Weight decay")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")

    # LoRA arguments
    parser.add_argument("--lora_r", type=int, default=16,
                       help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32,
                       help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.1,
                       help="LoRA dropout")

    # Other arguments
    parser.add_argument("--project_name", type=str, default="msf_feedback",
                       help="W&B project name")
    parser.add_argument("--report_to", type=str, default="wandb",
                       help="Reporting backend (wandb, tensorboard, none)")
    parser.add_argument("--gradient_checkpointing", action="store_true",
                       help="Use gradient checkpointing")
    parser.add_argument("--use_flash_attention", action="store_true",
                       help="Use flash attention (if available)")
    parser.add_argument("--load_in_8bit", action="store_true",
                       help="Load model in 8-bit quantization")

    return parser.parse_args()


def setup_model_and_tokenizer(args):
    """Load model and tokenizer."""
    print(f"Loading model from {args.model_name}")

    # Load tokenizer with fallback options
    model_class = AutoModelForCausalLM
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name,
            cache_dir=args.cache_dir,
            trust_remote_code=True
        )
    except Exception as e:
        print(f"Warning: Could not load tokenizer with trust_remote_code=True: {e}")
        print("Trying with legacy=True...")
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                args.model_name,
                cache_dir=args.cache_dir,
                legacy=True
            )
        except Exception as e2:
            print(f"Warning: Could not load tokenizer with legacy=True: {e2}")
            print("Trying default settings...")
            tokenizer = AutoTokenizer.from_pretrained(
                args.model_name,
                cache_dir=args.cache_dir
            )

    # Set pad token if needed
    if hasattr(tokenizer, 'pad_token') and tokenizer.pad_token is None:
        if hasattr(tokenizer, 'eos_token'):
            tokenizer.pad_token = tokenizer.eos_token
            if hasattr(tokenizer, 'eos_token_id'):
                tokenizer.pad_token_id = tokenizer.eos_token_id

    # Determine dtype
    if args.precision == "bf16":
        torch_dtype = torch.bfloat16
    elif args.precision == "fp16":
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    # Setup model loading kwargs
    model_kwargs = {
        "cache_dir": args.cache_dir,
        "device_map": "auto"
    }

    # Add dtype if not using 8-bit quantization
    if not args.load_in_8bit:
        model_kwargs["torch_dtype"] = torch_dtype

    # Add flash attention if requested
    if args.use_flash_attention:
        try:
            model_kwargs["attn_implementation"] = "flash_attention_2"
            print("Using Flash Attention 2")
        except Exception as e:
            print(f"Warning: Flash Attention 2 not available: {e}")
            print("Falling back to default attention")

    # Add 8-bit quantization if requested
    if args.load_in_8bit:
        try:
            from transformers import BitsAndBytesConfig
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_threshold=6.0
            )
            model_kwargs["quantization_config"] = quantization_config
            print("Using 8-bit quantization")
        except Exception as e:
            print(f"Warning: 8-bit quantization not available: {e}")
            print("Falling back to regular precision")
            model_kwargs["torch_dtype"] = torch_dtype

    model = model_class.from_pretrained(
        args.model_name,
        **model_kwargs
    )

    # Apply LoRA if requested
    if args.adapter_type == "lora":
        # CRITICAL: Enable input require grads BEFORE applying LoRA when using gradient checkpointing
        # This is required for PEFT to work correctly with gradient checkpointing
        if args.gradient_checkpointing:
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
                print("Enabled input require grads for gradient checkpointing with PEFT")
            elif hasattr(model, "gradient_checkpointing_enable"):
                # Fallback for models that don't have enable_input_require_grads
                pass

        print("Applying LoRA adapter...")
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none"
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

        # Verify LoRA parameters require gradients
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        non_trainable_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Non-trainable parameters: {non_trainable_params:,}")

        # Ensure model is in training mode
        model.train()

        # Verify some parameters actually require grad
        has_trainable = any(p.requires_grad for p in model.parameters())
        if not has_trainable:
            raise RuntimeError("No trainable parameters found! LoRA adapter may not be configured correctly.")

        # List a few trainable parameter names for debugging
        trainable_names = [name for name, param in model.named_parameters() if param.requires_grad]
        print(f"Sample trainable parameter names: {trainable_names[:5]}...")

    # Disable use_cache if gradient checkpointing will be enabled
    # TrainingArguments will handle the actual gradient checkpointing enable
    # We just need to set use_cache=False in the config
    if args.gradient_checkpointing:
        if hasattr(model, "config"):
            model.config.use_cache = False
            print("Disabled KV cache for gradient checkpointing (TrainingArguments will enable checkpointing)")

    return model, tokenizer


def compute_metrics(eval_preds):
    """Compute evaluation metrics."""
    predictions, labels = eval_preds

    # Simple accuracy on non-masked tokens
    predictions = predictions.argmax(axis=-1)

    # Only compute on non-masked tokens
    mask = (labels != -100)
    if mask.sum() > 0:
        accuracy = (predictions[mask] == labels[mask]).mean()
        return {"accuracy": float(accuracy)}

    return {"accuracy": 0.0}


def main():
    args = parse_args()

    # Set seed
    set_seed(args.seed)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Setup W&B
    os.environ["WANDB_PROJECT"] = args.project_name
    os.environ["WANDB_DIR"] = args.output_dir
    os.environ["WANDB_MODE"] = "offline"

    # Load model and tokenizer
    # Tokenizer is still needed for data collator (padding), even with pre-tokenized data
    model, tokenizer = setup_model_and_tokenizer(args)

    # Create datasets
    print("Loading datasets...")
    if args.pre_tokenized:
        print("Using pre-tokenized dataset (faster training, no on-the-fly tokenization)")
    train_dataset, eval_dataset = create_msf_datasets(
        train_path=args.dataset_path,
        eval_path=args.eval_dataset_path,
        tokenizer=tokenizer if not args.pre_tokenized else None,
        curriculum_fields=args.curriculum_fields,
        mask_curriculum_loss=args.mask_curriculum_loss,
        max_length=args.tokenizer_max_len,
        pre_tokenized=args.pre_tokenized
    )

    print(f"Train dataset size: {len(train_dataset)}")
    if eval_dataset:
        print(f"Eval dataset size: {len(eval_dataset)}")

    # Create data collator
    data_collator = MSFDataCollator(
        tokenizer=tokenizer,
        mask_curriculum_loss=args.mask_curriculum_loss,
        curriculum_fields=args.curriculum_fields
    )

    # Setup training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_steps=args.save_every,
        eval_steps=args.eval_every if eval_dataset else None,
        eval_strategy="steps" if eval_dataset else "no",
        save_strategy="steps",
        load_best_model_at_end=True if eval_dataset else False,
        metric_for_best_model="accuracy" if eval_dataset else None,
        greater_is_better=True,
        bf16=(args.precision == "bf16"),
        fp16=(args.precision == "fp16"),
        gradient_checkpointing=args.gradient_checkpointing,
        report_to=args.report_to,
        seed=args.seed,
        remove_unused_columns=False,
        include_inputs_for_metrics=True,
    )

    # Create trainer
    trainer = MSFTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        eval_collator=data_collator,
        compute_metrics=compute_metrics if eval_dataset else None,
    )

    # Archive dataset samples
    eval_datasets_dict = {"eval": eval_dataset} if eval_dataset else {}
    archive_datasets(train_dataset, eval_datasets_dict, tokenizer, args.output_dir, n_samples=20)

    # Train
    print("Starting training...")
    trainer.train()

    # Save final model
    trainer.save_model()
    tokenizer.save_pretrained(args.output_dir)

    print(f"Training complete! Model saved to {args.output_dir}")


if __name__ == "__main__":
    main()
