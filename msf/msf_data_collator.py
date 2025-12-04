"""
Data collator for MSF (Model-Supervised Feedback) task with curriculum token masking.
"""

from typing import Any, Dict, List

import numpy as np
import torch
from transformers import PreTrainedTokenizer


class MSFDataCollator:
    """
    Data collator for feedback generation that masks curriculum tokens from loss.

    Following MSF Algorithm: fθ([CURR_g(x,t),x,y]), with no loss computed on curriculum tokens.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        mask_curriculum_loss: bool = True,
        curriculum_fields: str = "E,T,A,R"
    ):
        """
        Args:
            tokenizer: Tokenizer to use
            mask_curriculum_loss: Whether to mask curriculum tokens from loss
            curriculum_fields: Comma-separated list of curriculum fields
        """
        self.tokenizer = tokenizer
        self.mask_curriculum_loss = mask_curriculum_loss
        self.curriculum_fields = [f.strip() for f in curriculum_fields.split(",")]

        # Pre-compute curriculum marker token IDs
        self.curriculum_marker_ids = {}
        self._tokenizer_encode = self._get_encode_method(tokenizer)
        for field in self.curriculum_fields:
            marker = f"[{field}]"
            marker_ids = self._tokenizer_encode(marker, add_special_tokens=False)
            self.curriculum_marker_ids[field] = marker_ids

    def _get_encode_method(self, tokenizer):
        """Get the appropriate encode method for the tokenizer."""
        if hasattr(tokenizer, 'encode'):
            return tokenizer.encode
        elif hasattr(tokenizer, '__call__'):
            # For tokenizers that use __call__, wrap it to extract input_ids
            def encode_wrapper(text, add_special_tokens=True):
                result = tokenizer(text, return_tensors=None, add_special_tokens=add_special_tokens)
                if isinstance(result, dict):
                    return result['input_ids']
                elif isinstance(result, list):
                    return result[0] if result else []
                else:
                    return list(result) if hasattr(result, '__iter__') else [result]
            return encode_wrapper
        else:
            raise ValueError(f"Tokenizer {type(tokenizer)} does not support encoding")

    def _find_curriculum_ranges(self, input_ids: List[int]) -> List[tuple]:
        """
        Find token ranges that belong to curriculum sections.
        Returns list of (start, end) tuples (inclusive).
        """
        ranges = []
        input_ids_array = np.array(input_ids)

        for field in self.curriculum_fields:
            marker_ids = self.curriculum_marker_ids[field]
            marker_len = len(marker_ids)

            # Find all occurrences of the marker
            for i in range(len(input_ids) - marker_len + 1):
                if input_ids[i:i+marker_len] == marker_ids:
                    # Found start of curriculum section
                    # Find the end (next newline or next curriculum marker or end of input)
                    start = i
                    end = start + marker_len

                    # Look for the end of this curriculum section
                    # Typically ends at a newline followed by non-whitespace or next marker
                    # For simplicity, we'll use a heuristic: find the next "[" that's a marker
                    # or go to a reasonable limit
                    max_search = min(start + 500, len(input_ids))  # Limit search
                    for j in range(start + marker_len, max_search):
                        # Check if we hit another curriculum marker
                        found_marker = False
                        for other_field in self.curriculum_fields:
                            other_marker = self.curriculum_marker_ids[other_field]
                            if j + len(other_marker) <= len(input_ids):
                                if input_ids[j:j+len(other_marker)] == other_marker:
                                    found_marker = True
                                    break

                        if found_marker:
                            end = j
                            break

                        # Check for end of section (newline followed by code block marker or next section)
                        if j < len(input_ids) - 1:
                            # Simple heuristic: if we see "```" or next "[", we're done
                            backtick_ids = self._tokenizer_encode("```", add_special_tokens=False)
                            bracket_ids = self._tokenizer_encode("[", add_special_tokens=False)
                            if (backtick_ids and input_ids[j] == backtick_ids[0]) or \
                               (bracket_ids and j > start + marker_len + 10 and input_ids[j] == bracket_ids[0]):
                                end = j
                                break

                    ranges.append((start, end))

        # Merge overlapping ranges
        if not ranges:
            return []

        ranges = sorted(ranges)
        merged = [ranges[0]]
        for current in ranges[1:]:
            last = merged[-1]
            if current[0] <= last[1]:
                merged[-1] = (last[0], max(last[1], current[1]))
            else:
                merged.append(current)

        return merged

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Collate a batch of examples.

        Features should have:
        - input_ids: List[int]
        - labels: List[int] (with -100 for masked tokens)
        - curriculum_mask: Optional[List[int]] (1 for curriculum, 0 for non-curriculum)
        """
        batch = {}
        all_input_ids = []
        all_labels = []
        MAX_ALLOWED_LENGTH = 16384  # Hard cap - nothing should exceed this

        for feature in features:
            input_ids = feature['input_ids']
            labels = feature['labels']

            # IMMEDIATE truncation - cap to MAX_ALLOWED_LENGTH before any processing
            if len(input_ids) > MAX_ALLOWED_LENGTH:
                print(f"Warning: Truncating input_ids from {len(input_ids)} to {MAX_ALLOWED_LENGTH} in collator")
                input_ids = input_ids[:MAX_ALLOWED_LENGTH]
                labels = labels[:MAX_ALLOWED_LENGTH]

            # Ensure labels and input_ids match in length
            if len(labels) != len(input_ids):
                min_len = min(len(labels), len(input_ids))
                input_ids = input_ids[:min_len]
                labels = labels[:min_len]

            # If curriculum_mask is provided, use it
            if 'curriculum_mask' in feature and feature['curriculum_mask'] is not None:
                curriculum_mask = feature['curriculum_mask']
                # Truncate curriculum_mask to match input_ids length
                if len(curriculum_mask) > len(input_ids):
                    curriculum_mask = curriculum_mask[:len(input_ids)]
                # Mask curriculum tokens in labels
                for i, is_curriculum in enumerate(curriculum_mask):
                    if is_curriculum and i < len(labels):
                        labels[i] = -100
            elif self.mask_curriculum_loss:
                # Find curriculum ranges and mask them
                curriculum_ranges = self._find_curriculum_ranges(input_ids)
                for start, end in curriculum_ranges:
                    for i in range(start, min(end, len(labels))):
                        labels[i] = -100

            # Final check - ensure we didn't exceed MAX_ALLOWED_LENGTH
            if len(input_ids) > MAX_ALLOWED_LENGTH:
                input_ids = input_ids[:MAX_ALLOWED_LENGTH]
                labels = labels[:MAX_ALLOWED_LENGTH]

            all_input_ids.append(input_ids)
            all_labels.append(labels)

        # Pad sequences
        # First, ensure no sequence exceeds MAX_ALLOWED_LENGTH (safety check)
        # This shouldn't happen if dataset truncation worked, but safety first
        MAX_ALLOWED_LENGTH = 16384  # Match the dataset max_length

        # Step 1: Truncate ALL sequences to MAX_ALLOWED_LENGTH if they exceed it
        # This must happen first, before any other processing
        for i in range(len(all_input_ids)):
            input_ids = all_input_ids[i]
            labels = all_labels[i]

            # Ensure labels and input_ids have the same length first
            if len(labels) != len(input_ids):
                min_len = min(len(labels), len(input_ids))
                input_ids = input_ids[:min_len]
                labels = labels[:min_len]

            # Force truncate to MAX_ALLOWED_LENGTH if exceeds
            if len(input_ids) > MAX_ALLOWED_LENGTH:
                print(f"Warning: Truncating sequence {i} from {len(input_ids)} to {MAX_ALLOWED_LENGTH} tokens in collator")
                all_input_ids[i] = input_ids[:MAX_ALLOWED_LENGTH]
                all_labels[i] = labels[:MAX_ALLOWED_LENGTH]
            else:
                all_input_ids[i] = input_ids
                all_labels[i] = labels

        # Step 2: Now calculate max_length in batch (should be <= MAX_ALLOWED_LENGTH)
        max_length_in_batch = max(len(ids) for ids in all_input_ids)
        max_length = min(max_length_in_batch, MAX_ALLOWED_LENGTH)

        # Step 3: Final safety - ensure ALL sequences are exactly max_length or less
        for i in range(len(all_input_ids)):
            input_ids = all_input_ids[i]
            labels = all_labels[i]

            # Ensure they're the same length
            if len(labels) != len(input_ids):
                min_len = min(len(labels), len(input_ids))
                input_ids = input_ids[:min_len]
                labels = labels[:min_len]

            # Truncate to max_length if needed (shouldn't be needed after step 1, but safety)
            if len(input_ids) > max_length:
                input_ids = input_ids[:max_length]
                labels = labels[:max_length]

            all_input_ids[i] = input_ids
            all_labels[i] = labels

        # Verify all sequences are now <= max_length
        for i, input_ids in enumerate(all_input_ids):
            if len(input_ids) > max_length:
                print(f"Error: Sequence {i} still has length {len(input_ids)} after truncation, forcing to {max_length}")
                all_input_ids[i] = all_input_ids[i][:max_length]
                all_labels[i] = all_labels[i][:max_length]
        padding_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id

        padded_input_ids = []
        padded_labels = []
        padded_attention_mask = []

        for idx, (input_ids, labels) in enumerate(zip(all_input_ids, all_labels)):
            # Ensure input_ids and labels are the same length before padding
            if len(labels) != len(input_ids):
                print(f"Warning: Sequence {idx} has mismatched lengths: input_ids={len(input_ids)}, labels={len(labels)}. Fixing...")
                min_len = min(len(labels), len(input_ids))
                input_ids = input_ids[:min_len]
                labels = labels[:min_len]

            # Ensure we don't exceed max_length
            if len(input_ids) > max_length:
                print(f"Warning: Sequence {idx} length {len(input_ids)} exceeds max_length {max_length}, truncating")
                input_ids = input_ids[:max_length]
                labels = labels[:max_length]

            # Pad input_ids
            pad_length = max_length - len(input_ids)
            if pad_length < 0:
                # This shouldn't happen after the check above, but safety check
                print(f"Error: Sequence {idx} still exceeds max_length after truncation!")
                input_ids = input_ids[:max_length]
                labels = labels[:max_length]
                pad_length = 0

            padded_input = input_ids + [padding_token_id] * pad_length
            padded_input_ids.append(padded_input)

            # Pad labels (use -100 for padding) - MUST be same length as padded_input
            padded_label = labels + [-100] * pad_length
            padded_labels.append(padded_label)

            # Verify they match
            if len(padded_input) != len(padded_label):
                raise ValueError(f"After padding, sequence {idx} has mismatched lengths: input_ids={len(padded_input)}, labels={len(padded_label)}")

            # Create attention mask
            attention_mask = [1] * len(input_ids) + [0] * pad_length
            padded_attention_mask.append(attention_mask)

        # Final verification: all sequences should be exactly max_length
        # This is critical - PyTorch requires all sequences to be the same length
        for i, (padded_input, padded_label) in enumerate(zip(padded_input_ids, padded_labels)):
            if len(padded_input) != max_length:
                print(f"Error: Padded sequence {i} has length {len(padded_input)}, expected {max_length}. Fixing...")
                # Fix it
                if len(padded_input) > max_length:
                    padded_input_ids[i] = padded_input[:max_length]
                    padded_labels[i] = padded_label[:max_length]
                else:
                    pad_needed = max_length - len(padded_input)
                    padded_input_ids[i] = padded_input + [padding_token_id] * pad_needed
                    padded_labels[i] = padded_label + [-100] * pad_needed

        # Final check before tensor creation - all must be exactly max_length
        lengths = [len(seq) for seq in padded_input_ids]
        if len(set(lengths)) > 1:
            print(f"Error: Sequences have different lengths: {lengths}. All should be {max_length}")
            # Force all to max_length
            for i in range(len(padded_input_ids)):
                if len(padded_input_ids[i]) != max_length:
                    if len(padded_input_ids[i]) > max_length:
                        padded_input_ids[i] = padded_input_ids[i][:max_length]
                        padded_labels[i] = padded_labels[i][:max_length]
                    else:
                        pad_needed = max_length - len(padded_input_ids[i])
                        padded_input_ids[i] = padded_input_ids[i] + [padding_token_id] * pad_needed
                        padded_labels[i] = padded_labels[i] + [-100] * pad_needed

        # One more verification - assert all are the same length before tensor creation
        final_lengths_input = [len(seq) for seq in padded_input_ids]
        final_lengths_labels = [len(seq) for seq in padded_labels]

        # Check input_ids lengths
        if len(set(final_lengths_input)) > 1:
            raise ValueError(f"Cannot create input_ids tensor: sequences have different lengths {final_lengths_input}. All should be {max_length}")

        # Check labels lengths
        if len(set(final_lengths_labels)) > 1:
            raise ValueError(f"Cannot create labels tensor: sequences have different lengths {final_lengths_labels}. All should be {max_length}")

        # Check that input_ids and labels match
        for i, (inp_len, lab_len) in enumerate(zip(final_lengths_input, final_lengths_labels)):
            if inp_len != lab_len:
                raise ValueError(f"Sequence {i}: input_ids length {inp_len} != labels length {lab_len}")

        batch['input_ids'] = torch.tensor(padded_input_ids, dtype=torch.long)
        batch['labels'] = torch.tensor(padded_labels, dtype=torch.long)
        batch['attention_mask'] = torch.tensor(padded_attention_mask, dtype=torch.long)

        return batch
