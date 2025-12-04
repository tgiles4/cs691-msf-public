#!/usr/bin/env python3
"""
Pre-tokenize the MSF dataset for faster training.

This script tokenizes the entire dataset and saves it in a format that can be
loaded directly without tokenization during training.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer

from msf.msf_prompts import MSF_TEMPLATE


def tokenize_example(
    example: Dict,
    tokenizer: AutoTokenizer,
    curriculum_fields: List[str],
    mask_curriculum_loss: bool,
    max_length: int
) -> Dict:
    """
    Tokenize a single example.

    Returns:
        Dict with 'input_ids', 'labels', 'curriculum_mask' (if applicable)
    """

    code = example['code']
    feedback = example['feedback']
    curriculum = example.get('curriculum', {})
    language = example.get('language', 'python')

    # Format prompt and response
    input_text, output_text = MSF_TEMPLATE.format_training_example(
        code=code,
        feedback=feedback,
        curriculum_fields=curriculum,
        active_fields=curriculum_fields,
        language=language,
        mask_curriculum=mask_curriculum_loss
    )

    # Tokenize
    # Handle standard tokenizers (including Llama-3.2-3B)
    if hasattr(tokenizer, 'encode'):
        # Standard tokenizer (most common)
        input_ids = tokenizer.encode(input_text, add_special_tokens=False)
        output_ids = tokenizer.encode(output_text, add_special_tokens=False)
    elif hasattr(tokenizer, 'tokenize'):
        # Some tokenizers use tokenize() method
        input_tokens = tokenizer.tokenize(input_text, add_special_tokens=False)
        output_tokens = tokenizer.tokenize(output_text, add_special_tokens=False)
        # Convert tokens to IDs
        input_ids = tokenizer.convert_tokens_to_ids(input_tokens)
        output_ids = tokenizer.convert_tokens_to_ids(output_tokens)
    elif hasattr(tokenizer, 'apply_chat_template'):
        # Tokenizers with apply_chat_template (e.g., instruction-tuned models) - tokenize directly
        # For text tokenization, we can use the tokenizer's __call__ method
        input_tokenized = tokenizer(input_text, return_tensors=None, add_special_tokens=False)
        output_tokenized = tokenizer(output_text, return_tensors=None, add_special_tokens=False)

        # Extract input_ids from the result
        if isinstance(input_tokenized, dict):
            input_ids = input_tokenized['input_ids']
        elif isinstance(input_tokenized, list):
            input_ids = input_tokenized
        else:
            input_ids = list(input_tokenized) if hasattr(input_tokenized, '__iter__') else [input_tokenized]

        if isinstance(output_tokenized, dict):
            output_ids = output_tokenized['input_ids']
        elif isinstance(output_tokenized, list):
            output_ids = output_tokenized
        else:
            output_ids = list(output_tokenized) if hasattr(output_tokenized, '__iter__') else [output_tokenized]

        # Flatten if nested
        if input_ids and isinstance(input_ids[0], list):
            input_ids = input_ids[0]
        if output_ids and isinstance(output_ids[0], list):
            output_ids = output_ids[0]
    else:
        raise ValueError(f"Tokenizer type {type(tokenizer)} not supported. Available methods: {dir(tokenizer)}")

    # Create labels - mask curriculum tokens if requested
    if mask_curriculum_loss:
        # Create labels: -100 for curriculum tokens in input, actual ids for output
        labels = [-100] * len(input_ids) + output_ids
    else:
        # Standard: mask input, compute loss on output
        labels = [-100] * len(input_ids) + output_ids

    # Truncate if needed
    total_length = len(input_ids) + len(output_ids)
    original_length = total_length

    if total_length > max_length:
        # Reserve space for output (feedback) - at least 512 tokens
        min_output_tokens = min(512, len(output_ids))
        max_input_tokens = max_length - min_output_tokens

        if len(input_ids) > max_input_tokens:
            # Truncate input from the beginning
            truncate_amount = len(input_ids) - max_input_tokens
            input_ids = input_ids[truncate_amount:]
            # Rebuild labels after truncating input
            labels = [-100] * len(input_ids) + output_ids

        # Truncate output_ids if still needed
        remaining = max_length - len(input_ids)
        if len(output_ids) > remaining:
            output_ids = output_ids[:remaining]
            # Rebuild labels with truncated output
            labels = [-100] * len(input_ids) + output_ids

        # Final safety check: ensure total length doesn't exceed max_length
        final_length = len(input_ids) + len(output_ids)
        if final_length > max_length:
            # Emergency truncation: truncate input further
            excess = final_length - max_length
            input_ids = input_ids[excess:]
            labels = [-100] * len(input_ids) + output_ids
            final_length = len(input_ids) + len(output_ids)

    # Final assertion
    assert len(input_ids) + len(output_ids) <= max_length, \
        f"Sequence length {len(input_ids) + len(output_ids)} exceeds max_length {max_length}"

    result = {
        'input_ids': input_ids,
        'labels': labels,
    }

    if mask_curriculum_loss:
        result['curriculum_mask'] = [1] * len(input_ids) + [0] * len(output_ids)

    return result


def main():
    parser = argparse.ArgumentParser(description="Pre-tokenize MSF dataset")
    parser.add_argument("--input_file", type=str, required=True,
                       help="Input dataset file (Parquet format)")
    parser.add_argument("--output_file", type=str, required=True,
                       help="Output file path (will be saved as Parquet)")
    parser.add_argument("--model_name", type=str, default="meta-llama/Llama-3.2-3B",
                       help="Tokenizer model name")
    parser.add_argument("--curriculum_fields", type=str, default="E,T,A,R",
                       help="Comma-separated curriculum fields")
    parser.add_argument("--mask_curriculum_loss", action="store_true",
                       help="Mask curriculum tokens from loss")
    parser.add_argument("--max_length", type=int, default=16384,
                       help="Maximum sequence length")
    parser.add_argument("--batch_size", type=int, default=100,
                       help="Batch size for processing")

    args = parser.parse_args()

    print(f"Loading tokenizer: {args.model_name}")

    # Load tokenizer with fallback options
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name,
            trust_remote_code=True
        )
    except Exception as e:
        print(f"Error loading tokenizer with trust_remote_code=True: {e}")
        print("Trying with legacy=True...")
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                args.model_name,
                legacy=True
            )
        except Exception as e2:
            print(f"Error loading tokenizer with legacy=True: {e2}")
            print("Trying default settings...")
            tokenizer = AutoTokenizer.from_pretrained(
                args.model_name
            )

    # Set pad token if needed
    if hasattr(tokenizer, 'pad_token') and tokenizer.pad_token is None:
        if hasattr(tokenizer, 'eos_token'):
            tokenizer.pad_token = tokenizer.eos_token
            if hasattr(tokenizer, 'eos_token_id'):
                tokenizer.pad_token_id = tokenizer.eos_token_id

    curriculum_fields = [f.strip() for f in args.curriculum_fields.split(",")]

    print(f"Loading dataset from {args.input_file}")
    df = pd.read_parquet(args.input_file)
    print(f"Loaded {len(df)} examples")

    # Tokenize all examples
    print("Tokenizing examples...")
    tokenized_examples = []

    for idx, row in df.iterrows():
        example = row.to_dict()

        try:
            tokenized = tokenize_example(
                example=example,
                tokenizer=tokenizer,
                curriculum_fields=curriculum_fields,
                mask_curriculum_loss=args.mask_curriculum_loss,
                max_length=args.max_length
            )
            tokenized_examples.append(tokenized)

            if (idx + 1) % 100 == 0:
                print(f"Tokenized {idx + 1}/{len(df)} examples...")
        except Exception as e:
            print(f"Error tokenizing example {idx}: {e}")
            continue

    print(f"Tokenized {len(tokenized_examples)} examples successfully")

    # Save as Parquet
    print(f"Saving tokenized dataset to {args.output_file}")
    output_path = Path(args.output_file)
    if output_path.suffix.lower() != '.parquet':
        output_path = output_path.with_suffix('.parquet')

    # Convert to HuggingFace Dataset and save
    dataset = Dataset.from_list(tokenized_examples)
    dataset.to_parquet(str(output_path))

    print(f"Saved tokenized dataset with {len(tokenized_examples)} examples to {output_path}")
    print("Done!")


if __name__ == "__main__":
    main()
