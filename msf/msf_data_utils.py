"""
Data utilities for MSF (Model-Supervised Feedback) dataset processing.
"""

import json
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from datasets import Dataset as HFDataset
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

from msf.msf_prompts import MSF_TEMPLATE


class MSFDataset(Dataset):
    """Dataset for feedback generation with curriculum fields.

    Supports both raw data (with tokenization) and pre-tokenized data.
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: PreTrainedTokenizer = None,
        curriculum_fields: str = "E,T,A,R",
        mask_curriculum_loss: bool = True,
        max_length: int = 16384,
        split: str = "train",
        pre_tokenized: bool = False
    ):
        """
        Args:
            data_path: Path to data file (JSONL, Arrow, or Parquet)
            tokenizer: Tokenizer to use (required if pre_tokenized=False)
            curriculum_fields: Comma-separated list of curriculum fields (e.g., "E,T,A,R")
            mask_curriculum_loss: Whether to mask curriculum tokens from loss
            max_length: Maximum sequence length
            split: "train" or "eval"
            pre_tokenized: If True, expects pre-tokenized data with 'input_ids' and 'labels'
        """
        self.pre_tokenized = pre_tokenized
        self.tokenizer = tokenizer
        self.curriculum_fields = [f.strip() for f in curriculum_fields.split(",")]
        self.mask_curriculum_loss = mask_curriculum_loss
        self.max_length = max_length
        self._split = split  # Store as private attr to avoid conflict with Dataset.split property

        if not pre_tokenized and tokenizer is None:
            raise ValueError("tokenizer is required when pre_tokenized=False")

        # Load data - support multiple formats
        from pathlib import Path
        data_path_obj = Path(data_path)

        if data_path_obj.suffix.lower() == '.parquet':
            # Load from Parquet (fastest for HuggingFace)
            dataset = HFDataset.from_parquet(str(data_path))
            self.examples = dataset.to_list()
            print(f"Loaded {len(self.examples)} examples from Parquet file: {data_path}")
        elif data_path_obj.suffix.lower() == '.arrow' or (data_path_obj.is_dir() and (data_path_obj / "dataset_info.json").exists()):
            # Load from Arrow format (HuggingFace dataset directory)
            dataset = HFDataset.load_from_disk(str(data_path))
            self.examples = dataset.to_list()
            print(f"Loaded {len(self.examples)} examples from Arrow/Dataset directory: {data_path}")
        else:
            # Default: Load from JSONL
            self.examples = []
            with open(data_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        self.examples.append(json.loads(line))
            print(f"Loaded {len(self.examples)} examples from JSONL file: {data_path}")

        # Verify pre-tokenized data has required fields
        if pre_tokenized and len(self.examples) > 0:
            required_fields = ['input_ids', 'labels']
            missing = [f for f in required_fields if f not in self.examples[0]]
            if missing:
                raise ValueError(f"Pre-tokenized data missing required fields: {missing}")
            print(f"Using pre-tokenized data (no tokenization during training)")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        # torch.utils.data.Dataset only passes single integer indices
        # The DataLoader handles batching
        if self.pre_tokenized:
            # Return pre-tokenized data directly
            example = self.examples[idx]
            result = {
                'input_ids': example['input_ids'],
                'labels': example['labels'],
            }
            if 'curriculum_mask' in example:
                result['curriculum_mask'] = example['curriculum_mask']
            return result
        else:
            # Tokenize on-the-fly
            return self._process_example(self.examples[idx])

    def _process_example(self, example):
        """Process a single example and return tokenized data.

        Only used when pre_tokenized=False.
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
            active_fields=self.curriculum_fields,
            language=language,
            mask_curriculum=self.mask_curriculum_loss
        )

        # Tokenize - handle standard tokenizers (including Llama-3.2-3B)
        input_ids = self._tokenize_text(input_text)
        output_ids = self._tokenize_text(output_text)

    def _tokenize_text(self, text):
        """Tokenize text, handling standard tokenizers (including Llama-3.2-3B)."""
        if hasattr(self.tokenizer, 'encode'):
            return self.tokenizer.encode(text, add_special_tokens=False)
        elif hasattr(self.tokenizer, '__call__'):
            # Tokenizers with __call__ method - use __call__ method
            result = self.tokenizer(text, return_tensors=None, add_special_tokens=False)
            if isinstance(result, dict):
                ids = result['input_ids']
            elif isinstance(result, list):
                ids = result[0] if result else []
            else:
                ids = list(result) if hasattr(result, '__iter__') else [result]
            # Flatten if nested
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            return ids
        else:
            raise ValueError(f"Tokenizer {type(self.tokenizer)} does not support tokenization")

        # Create labels - mask curriculum tokens if requested
        if self.mask_curriculum_loss:
            # Find curriculum sections in input and mask them in labels
            # The curriculum is in the input, so we need to identify those tokens
            full_text = input_text + output_text
            full_ids = self.tokenizer.encode(full_text, add_special_tokens=False)

            # Find curriculum markers in the text
            curriculum_markers = [f"[{field}]" for field in self.curriculum_fields]
            curriculum_start_markers = [self._tokenize_text(f"[{field}]") for field in self.curriculum_fields]

            # Create labels: -100 for curriculum tokens in input, actual ids for output
            labels = [-100] * len(input_ids) + output_ids

            # More precise: mask tokens between curriculum markers
            # For simplicity, we'll mask the entire input part (curriculum + code)
            # and only compute loss on the feedback part
            # This is handled in the data collator
        else:
            # Standard: mask input, compute loss on output
            labels = [-100] * len(input_ids) + output_ids

        # Truncate if needed
        # IMPORTANT: With long code examples, we need to be smart about truncation
        # Priority: Keep as much code as possible, truncate curriculum fields if needed
        total_length = len(input_ids) + len(output_ids)
        original_length = total_length

        if total_length > self.max_length:
            # Reserve space for output (feedback) - at least 512 tokens, but prefer keeping more
            min_output_tokens = min(512, len(output_ids))
            max_input_tokens = self.max_length - min_output_tokens

            if len(input_ids) > max_input_tokens:
                # Truncate input from the beginning (remove curriculum fields first if possible)
                # For now, simple truncation from the start
                truncate_amount = len(input_ids) - max_input_tokens
                input_ids = input_ids[truncate_amount:]
                # Rebuild labels after truncating input (input is masked, output is not)
                labels = [-100] * len(input_ids) + output_ids

            # Truncate output_ids if still needed
            remaining = self.max_length - len(input_ids)
            if len(output_ids) > remaining:
                output_ids = output_ids[:remaining]
                # Rebuild labels with truncated output
                labels = [-100] * len(input_ids) + output_ids

            # Final safety check: ensure total length doesn't exceed max_length
            final_length = len(input_ids) + len(output_ids)
            if final_length > self.max_length:
                # Emergency truncation: truncate input further
                excess = final_length - self.max_length
                input_ids = input_ids[excess:]
                labels = [-100] * len(input_ids) + output_ids
                final_length = len(input_ids) + len(output_ids)

            # Warn if truncation happened (only occasionally to avoid spam)
            if not hasattr(self, '_truncation_warn_count'):
                self._truncation_warn_count = 0
            self._truncation_warn_count += 1

            if self._truncation_warn_count <= 5 or self._truncation_warn_count % 100 == 0:
                print(f"Warning: Truncated example from {original_length} to {len(input_ids) + len(output_ids)} tokens (occurrence #{self._truncation_warn_count})")

        # Final assertion to ensure we never exceed max_length
        assert len(input_ids) + len(output_ids) <= self.max_length, \
            f"Sequence length {len(input_ids) + len(output_ids)} exceeds max_length {self.max_length}"

        return {
            'input_ids': input_ids,
            'labels': labels,
            'curriculum_mask': [1] * len(input_ids) + [0] * len(output_ids) if self.mask_curriculum_loss else None
        }


def create_msf_datasets(
    train_path: str,
    eval_path: Optional[str],
    tokenizer: PreTrainedTokenizer = None,
    curriculum_fields: str = "E,T,A,R",
    mask_curriculum_loss: bool = True,
    max_length: int = 16384,
    pre_tokenized: bool = False
):
    """Create train and eval datasets.

    Args:
        train_path: Path to training dataset
        eval_path: Path to evaluation dataset (optional)
        tokenizer: Tokenizer (required if pre_tokenized=False)
        curriculum_fields: Comma-separated curriculum fields
        mask_curriculum_loss: Whether to mask curriculum tokens
        max_length: Maximum sequence length
        pre_tokenized: If True, expects pre-tokenized data
    """
    train_dataset = MSFDataset(
        train_path,
        tokenizer=tokenizer,
        curriculum_fields=curriculum_fields,
        mask_curriculum_loss=mask_curriculum_loss,
        max_length=max_length,
        split="train",
        pre_tokenized=pre_tokenized
    )

    eval_dataset = None
    if eval_path:
        eval_dataset = MSFDataset(
            eval_path,
            tokenizer=tokenizer,
            curriculum_fields=curriculum_fields,
            mask_curriculum_loss=mask_curriculum_loss,
            max_length=max_length,
            split="eval",
            pre_tokenized=pre_tokenized
        )

    return train_dataset, eval_dataset
