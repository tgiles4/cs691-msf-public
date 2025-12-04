#!/usr/bin/env python3
"""
Preprocess Menagerie and QuixBugs datasets for MSF (Model-Supervised Feedback) task.

This script:
1. Loads Menagerie dataset (Java code with instructor feedback)
   - Reads grades.csv with columns: assignment_number, comments (feedback), skill, grade
   - Groups feedback by assignment (combines feedback from all skills)
   - Loads source code from anonymised_assignments/ directories organized by academic year
2. Loads QuixBugs dataset (Python bugs) from HuggingFace
3. Extracts/generates curriculum fields (E, T, A, R)
4. Generates synthetic feedback for QuixBugs using Mistral-7B-Instruct-v0.2
5. Outputs combined dataset as Parquet file

Requirements:
    pip install -r requirements.txt
"""

import argparse
import difflib
import json
import os
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import tree_sitter_java
import tree_sitter_python
# Required dependencies
from datasets import Dataset, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
# Tree-sitter for unified AST parsing (required)
from tree_sitter import Language, Parser

# Initialize parsers for both languages
# tree-sitter-python and tree-sitter-java export language() functions
python_language = Language(tree_sitter_python.language())
python_parser = Parser(python_language)

java_language = Language(tree_sitter_java.language())
java_parser = Parser(java_language)

print("✓ tree-sitter parsers initialized for Python and Java")


def extract_error_trace(code: str, language: str = "python") -> Optional[str]:
    """
    Extract error trace from code execution or test results.
    For QuixBugs, we can try to execute and catch errors.
    For Menagerie, error info may be in metadata.
    """
    if language == "python":
        try:
            compile(code, "<string>", "exec")
            return None  # No syntax error
        except SyntaxError as e:
            return f"SyntaxError: {e.msg}\nLine {e.lineno}: {e.text}"
        except Exception as e:
            return f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()[:500]}"
    return None


def extract_test_failure(test_name: str = None, expected: str = None, actual: str = None) -> Optional[str]:
    """Extract test failure information."""
    if test_name and expected and actual:
        diff = "\n".join(difflib.unified_diff(
            expected.splitlines(),
            actual.splitlines(),
            lineterm="",
            fromfile="expected",
            tofile="actual"
        )[:10])  # Limit to first 10 lines
        return f"Test: {test_name}\nAssertion failed:\n{diff}"
    return None


def extract_ast_summary(code: str, language: str = "python") -> Optional[str]:
    """
    Extract Abstract Syntax Tree summary using tree-sitter (unified for Python and Java).
    """
    try:
        # Select parser based on language
        if language == "python":
            parser = python_parser
            function_node_type = "function_definition"
            class_node_type = "class_definition"
            method_node_type = "function_definition"
        elif language == "java":
            parser = java_parser
            function_node_type = "method_declaration"
            class_node_type = "class_declaration"
            method_node_type = "method_declaration"
        else:
            return None

        # Parse code
        tree = parser.parse(bytes(code, "utf8"))
        root_node = tree.root_node

        summary = []
        classes = []
        functions = []
        methods = []
        fields = []
        node_types = {}

        def traverse(node):
            """Recursively traverse the AST and collect information."""
            node_type = node.type
            node_types[node_type] = node_types.get(node_type, 0) + 1

            # Extract class/class declarations
            if node_type == class_node_type:
                class_name = None
                for child in node.children:
                    if child.type == "identifier":
                        class_name = code[child.start_byte:child.end_byte]
                        break
                if class_name:
                    classes.append(class_name)

            # Extract function/method declarations
            elif node_type == function_node_type or node_type == method_node_type:
                func_name = None
                for child in node.children:
                    if child.type == "identifier":
                        func_name = code[child.start_byte:child.end_byte]
                        break
                if func_name:
                    if language == "java":
                        methods.append(func_name)
                    else:
                        functions.append(func_name)

            # Extract field declarations (Java only)
            elif language == "java" and node_type == "field_declaration":
                field_name = None
                for child in node.children:
                    if child.type == "variable_declarator":
                        for grandchild in child.children:
                            if grandchild.type == "identifier":
                                field_name = code[grandchild.start_byte:grandchild.end_byte]
                                break
                        if field_name:
                            break
                if field_name:
                    fields.append(field_name)

            # Recursively process children
            for child in node.children:
                traverse(child)

        traverse(root_node)

        # Build summary
        if classes:
            summary.append(f"Classes: {', '.join(classes[:5])}")
        if functions:
            summary.append(f"Functions: {', '.join(functions[:10])}")
        if methods:
            summary.append(f"Methods: {', '.join(methods[:10])}")
        if fields:
            summary.append(f"Fields: {', '.join(fields[:10])}")

        # Add node type statistics (most common)
        top_node_types = sorted(node_types.items(), key=lambda x: x[1], reverse=True)[:10]
        summary.append(f"Node types: {dict(top_node_types)}")

        return "\n".join(summary) if summary else "AST parsed but no significant structures found"
    except Exception as e:
        print(f"Warning: AST parsing failed for {language}: {e}")
        return None


def extract_runtime_snapshot(code: str, error_line: Optional[int] = None) -> Optional[str]:
    """
    Extract runtime snapshot - key variable values at failure line.
    This is simplified - in practice, you'd need to instrument the code.
    """
    if error_line:
        lines = code.split('\n')
        if 0 <= error_line - 1 < len(lines):
            context = "\n".join(lines[max(0, error_line-3):error_line+1])
            return f"Context around line {error_line}:\n{context}"
    return None


def generate_synthetic_feedback_quixbugs(buggy_code: str, fixed_code: str, bug_name: str) -> str:
    """
    Generate synthetic feedback for QuixBugs by analyzing the diff.
    The feedback should NOT give away the answer but guide the student.
    This is a fallback method if LLM generation is not available.
    """
    # Find the key differences
    buggy_lines = buggy_code.split('\n')
    fixed_lines = fixed_code.split('\n')

    diff = list(difflib.unified_diff(buggy_lines, fixed_lines, lineterm="", n=0))

    # Analyze the change
    feedback_parts = []

    # Look for common bug patterns
    if any('=' in line and '==' not in line for line in diff if line.startswith('-')):
        feedback_parts.append("Check your variable assignments. Are you using the correct operator?")

    if any('range' in line.lower() for line in diff):
        feedback_parts.append("Review your loop boundaries. Consider edge cases.")

    if any('return' in line.lower() for line in diff):
        feedback_parts.append("Verify that your function returns the correct value in all cases.")

    if any('if' in line.lower() or 'else' in line.lower() for line in diff):
        feedback_parts.append("Double-check your conditional logic and ensure all cases are handled.")

    if not feedback_parts:
        feedback_parts.append("There's a logical error in your implementation. Trace through your code step by step with a simple example.")

    return " ".join(feedback_parts)


def find_assignment_code(assignment_number: float, menagerie_path: Path) -> Optional[str]:
    """
    Find the source code for a given assignment number.
    Searches in anonymised_assignments directories organized by academic year.
    """
    assignment_num = int(assignment_number)

    # Possible academic year directories
    academic_years = ["18_19", "19_20", "20_21", "21_22", "18/19", "19/20", "20/21", "21/22"]

    # Look for anonymised_assignments directory
    anonymised_base = menagerie_path / "anonymised_assignments"
    if not anonymised_base.exists():
        # Try parent directory
        anonymised_base = menagerie_path.parent / "anonymised_assignments"

    if not anonymised_base.exists():
        # Debug: print what we're looking for
        if assignment_num == 1:  # Only print once for first assignment
            print(f"Debug: Looking for anonymised_assignments in:")
            print(f"  {menagerie_path / 'anonymised_assignments'}")
            print(f"  {menagerie_path.parent / 'anonymised_assignments'}")
        return None

    # Try different naming conventions for assignment directories/files
    possible_names = [
        str(assignment_num),
        f"{assignment_num:03d}",
        f"assignment_{assignment_num}",
        f"submission_{assignment_num}",
    ]

    # Search in each academic year directory
    for year_dir in academic_years:
        year_path = anonymised_base / year_dir
        if not year_path.exists():
            continue

        for name in possible_names:
            # Try as directory
            assignment_dir = year_path / name
            if assignment_dir.exists() and assignment_dir.is_dir():
                # Collect all Java files in the directory
                java_files = list(assignment_dir.rglob("*.java"))
                if java_files:
                    # Concatenate all Java files
                    code_parts = []
                    for java_file in sorted(java_files):
                        try:
                            with open(java_file, 'r', encoding='utf-8', errors='ignore') as f:
                                code_parts.append(f"// File: {java_file.name}\n{f.read()}")
                        except:
                            continue
                    if code_parts:
                        return "\n\n".join(code_parts)

            # Try as single Java file
            java_file = year_path / f"{name}.java"
            if java_file.exists():
                try:
                    with open(java_file, 'r', encoding='utf-8', errors='ignore') as f:
                        return f.read()
                except:
                    continue

    # If not found in year directories, search recursively
    for java_file in anonymised_base.rglob("*.java"):
        # Check if filename or parent directory matches assignment number
        if str(assignment_num) in java_file.stem or str(assignment_num) in java_file.parent.name:
            try:
                # If it's in a directory that might contain multiple files, collect all
                assignment_dir = java_file.parent
                java_files = list(assignment_dir.glob("*.java"))
                if len(java_files) > 1:
                    code_parts = []
                    for jf in sorted(java_files):
                        try:
                            with open(jf, 'r', encoding='utf-8', errors='ignore') as f:
                                code_parts.append(f"// File: {jf.name}\n{f.read()}")
                        except:
                            continue
                    if code_parts:
                        return "\n\n".join(code_parts)
                else:
                    with open(java_file, 'r', encoding='utf-8', errors='ignore') as f:
                        return f.read()
            except:
                continue

    return None


def load_menagerie(menagerie_dir: str) -> List[Dict[str, Any]]:
    """
    Load Menagerie dataset.
    Expected structure:
    - grades.csv with columns: assignment_number, comments (feedback), skill, etc.
    - Source code in anonymised_assignments/ organized by academic year (18/19, 19/20, 20/21, 21/22)

    Note: grades.csv contains feedback but NOT code. Code must be loaded separately from
    anonymised_assignments directories.
    """
    examples = []
    menagerie_path = Path(menagerie_dir)

    # Try to find grades.csv (could be grades.csv or menagerie_grades.csv)
    grades_file = menagerie_path / "grades.csv"
    if not grades_file.exists():
        grades_file = menagerie_path / "menagerie_grades.csv"
    if not grades_file.exists() and menagerie_path.parent.exists():
        # Try in parent data directory
        grades_file = menagerie_path.parent / "menagerie_grades.csv"

    if not grades_file.exists():
        print(f"Warning: Could not find grades.csv in {menagerie_dir}")
        print(f"  Searched for: {menagerie_path / 'grades.csv'}")
        print(f"  Searched for: {menagerie_path / 'menagerie_grades.csv'}")
        if menagerie_path.parent.exists():
            print(f"  Searched for: {menagerie_path.parent / 'menagerie_grades.csv'}")
        return examples

    print(f"Found grades file: {grades_file}")
    import pandas as pd
    df = pd.read_csv(grades_file)
    print(f"Loaded {len(df)} rows from grades file")

    # Group feedback by assignment_number
    # Each assignment can have multiple rows (one per skill: Readability, Correctness, Code Elegance, Documentation)
    assignment_feedback = {}

    for _, row in df.iterrows():
        if pd.isna(row.get('assignment_number')) or pd.isna(row.get('comments')):
            continue

        assignment_num = float(row['assignment_number'])
        skill = str(row.get('skill', '')).strip()
        comment = str(row['comments']).strip()

        if assignment_num not in assignment_feedback:
            assignment_feedback[assignment_num] = {
                'skills': {},
                'grades': {}
            }

        # Store feedback by skill
        if skill:
            assignment_feedback[assignment_num]['skills'][skill] = comment
            if pd.notna(row.get('grade')):
                assignment_feedback[assignment_num]['grades'][skill] = str(row['grade']).strip()

    print(f"Found {len(assignment_feedback)} unique assignments in grades file")

    # Combine feedback from all skills into comprehensive feedback
    found_code_count = 0
    missing_code_count = 0
    for assignment_num, feedback_data in assignment_feedback.items():
        # Combine all skill feedbacks
        feedback_parts = []
        for skill in ['Correctness', 'Code Elegance', 'Readability', 'Documentation']:
            if skill in feedback_data['skills']:
                skill_feedback = feedback_data['skills'][skill]
                grade = feedback_data['grades'].get(skill, '')
                if grade:
                    feedback_parts.append(f"{skill} ({grade}): {skill_feedback}")
                else:
                    feedback_parts.append(f"{skill}: {skill_feedback}")

        if not feedback_parts:
            continue

        combined_feedback = "\n\n".join(feedback_parts)

        # Find the source code for this assignment
        code = find_assignment_code(assignment_num, menagerie_path)

        if code is None:
            missing_code_count += 1
            if missing_code_count <= 5:  # Only print first 5 warnings
                print(f"Warning: Could not find source code for assignment {int(assignment_num)}")
            # Still create example but mark code as missing
            code = f"// Source code not found for assignment {int(assignment_num)}"
        else:
            found_code_count += 1

        # Extract curriculum fields
        error_trace = extract_error_trace(code, "java")
        ast_summary = extract_ast_summary(code, "java")

        examples.append({
            "code": code,
            "feedback": combined_feedback,
            "language": "java",
            "curriculum": {
                "E": error_trace or "No error trace available",
                "T": extract_test_failure() or "Test failure information not available",
                "A": ast_summary or "AST summary not available",
                "R": extract_runtime_snapshot(code) or "Runtime snapshot not available"
            },
            "source": "menagerie",
            "assignment_number": int(assignment_num)
        })

    # Also try JSON files as fallback
    for json_file in menagerie_path.glob("*.json"):
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
                if isinstance(data, list):
                    for item in data:
                        if 'code' in item and 'feedback' in item:
                            code = item['code']
                            feedback = item['feedback']
                            examples.append({
                                "code": code,
                                "feedback": feedback,
                                "language": item.get("language", "java"),
                                "curriculum": {
                                    "E": item.get("error_trace", "No error trace available"),
                                    "T": item.get("test_failure", "Test failure information not available"),
                                    "A": item.get("ast_summary", "AST summary not available"),
                                    "R": item.get("runtime_snapshot", "Runtime snapshot not available")
                                },
                                "source": "menagerie"
                            })
        except:
            continue

    if len(assignment_feedback) > 0:
        print(f"Menagerie summary: {found_code_count} assignments with code, {missing_code_count} without code")

    print(f"Total Menagerie examples created: {len(examples)}")
    return examples


def load_quixbugs(
    generate_feedback: bool = True
) -> List[Dict[str, Any]]:
    """
    Load QuixBugs dataset from HuggingFace.

    Args:
        generate_feedback: Whether to generate feedback

    Returns:
        List of examples with code, feedback, and curriculum fields
    """
    # Hardcoded to use Mistral 7B for feedback generation
    llm_model = "mistralai/Mistral-7B-Instruct-v0.2"
    llm_device = "auto"
    examples = []

    # Load from HuggingFace datasets (required)
    print("Loading QuixBugs dataset from HuggingFace...")
    dataset = load_dataset("Muennighoff/quixbugs")

    # Get the appropriate split (usually 'train' or 'default')
    split_name = list(dataset.keys())[0] if dataset.keys() else 'train'
    data = dataset[split_name]

    print(f"Loaded {len(data)} examples from QuixBugs dataset")

    # Load Mistral 7B model for feedback generation
    model = None
    tokenizer = None
    if generate_feedback:
        try:
            print(f"Loading local LLM model {llm_model} for feedback generation...")
            print(f"CUDA available: {torch.cuda.is_available()}")
            if torch.cuda.is_available():
                print(f"GPU: {torch.cuda.get_device_name(0)}")
                print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

            tokenizer = AutoTokenizer.from_pretrained(
                llm_model,
                trust_remote_code=True
            )
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            # Determine dtype based on GPU memory
            if torch.cuda.is_available():
                gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
                if gpu_memory_gb < 16:
                    # Try 8-bit quantization for smaller GPUs (optional)
                    try:
                        from transformers import BitsAndBytesConfig
                        print("Using 8-bit quantization for smaller GPU...")
                        quantization_config = BitsAndBytesConfig(
                            load_in_8bit=True,
                            llm_int8_threshold=6.0
                        )
                        model = AutoModelForCausalLM.from_pretrained(
                            llm_model,
                            quantization_config=quantization_config,
                            device_map=llm_device,
                            trust_remote_code=True,
                            low_cpu_mem_usage=True
                        )
                    except ImportError:
                        print("BitsAndBytesConfig not available, using bfloat16 instead...")
                        model = AutoModelForCausalLM.from_pretrained(
                            llm_model,
                            torch_dtype=torch.bfloat16,
                            device_map=llm_device,
                            trust_remote_code=True,
                            low_cpu_mem_usage=True
                        )
                else:
                    # Use bfloat16 for larger GPUs
                    model = AutoModelForCausalLM.from_pretrained(
                        llm_model,
                        torch_dtype=torch.bfloat16,
                        device_map=llm_device,
                        trust_remote_code=True,
                        low_cpu_mem_usage=True
                    )
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    llm_model,
                    torch_dtype=torch.float32,
                    device_map=llm_device,
                    trust_remote_code=True,
                    low_cpu_mem_usage=True
                )
            print("✓ LLM model loaded successfully")
        except Exception as e:
            print(f"✗ Error loading LLM model: {e}")
            import traceback
            traceback.print_exc()
            raise

    for i, item in enumerate(data):
                buggy_code = item.get('buggy_program', '')
                solution = item.get('solution', '')
                docstring = item.get('docstring', '')
                test_cases = item.get('test_cases', '')

                if not buggy_code:
                    continue

                # Generate feedback
                if generate_feedback:
                    if model is not None and tokenizer is not None:
                        # Use local model
                        try:
                            # Create prompt
                            prompt = f"""You are a code evaluator providing feedback on a student's Python code submission. Analyze the buggy code and provide comprehensive feedback in the following format, similar to how CS1 assignments are graded:

Buggy Code:
```python
{buggy_code}
```

Function Documentation:
{docstring}

Test Cases:
{test_cases}

Correct Solution (for reference only - do not reveal this directly in feedback):
```python
{solution}
```

Please provide feedback across four dimensions, similar to CS1 assignment grading:

1. **Correctness**: Evaluate whether the code meets the requirements and handles edge cases correctly. Identify the specific bug without giving away the solution.

2. **Code Elegance**: Assess the code structure, use of appropriate data structures, algorithm efficiency, and overall design quality.

3. **Readability**: Evaluate code organization, meaningful variable/function names, consistent indentation, whitespace usage, and overall clarity.

4. **Documentation**: Assess whether the code is well-documented with clear comments explaining complex logic (if applicable).

Format your response as:
Correctness: [feedback]
Code Elegance: [feedback]
Readability: [feedback]
Documentation: [feedback]

Provide constructive, specific feedback that guides the student without directly revealing the solution."""

                            # Tokenize and generate
                            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)

                            # Move inputs to the same device as the model
                            model_device = next(model.parameters()).device
                            inputs = {k: v.to(model_device) for k, v in inputs.items()}

                            with torch.no_grad():
                                outputs = model.generate(
                                    **inputs,
                                    max_new_tokens=512,
                                    temperature=0.7,
                                    do_sample=True,
                                    eos_token_id=tokenizer.eos_token_id,
                                    pad_token_id=tokenizer.pad_token_id
                                )

                            # Decode response
                            feedback = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()

                            if not feedback or len(feedback) < 50:
                                # Fallback if LLM output is too short
                                feedback = generate_synthetic_feedback_quixbugs(buggy_code, solution, f"bug_{i}")
                        except Exception as e:
                            print(f"Warning: LLM generation failed for example {i}: {e}. Using fallback.")
                            feedback = generate_synthetic_feedback_quixbugs(buggy_code, solution, f"bug_{i}")
                    else:
                        feedback = generate_synthetic_feedback_quixbugs(buggy_code, solution, f"bug_{i}")
                else:
                    feedback = "Review your code for logical errors."

                # Extract curriculum fields
                error_trace = extract_error_trace(buggy_code, "python")
                ast_summary = extract_ast_summary(buggy_code, "python")

                # Format test cases for curriculum field T
                test_failure = None
                if test_cases:
                    test_failure = f"Test cases: {test_cases}"

                examples.append({
                    "code": buggy_code,
                    "feedback": feedback,
                    "language": "python",
                    "curriculum": {
                        "E": error_trace or "No error trace available",
                        "T": test_failure or "Test failure information not available",
                        "A": ast_summary or "AST summary not available",
                        "R": extract_runtime_snapshot(buggy_code) or "Runtime snapshot not available"
                    },
                    "source": "quixbugs",
                    "bug_name": f"bug_{i}"
                })

    print(f"Processed {len(examples)} examples from QuixBugs")
    return examples


def main():
    parser = argparse.ArgumentParser(description="Preprocess Menagerie and QuixBugs datasets")
    parser.add_argument("--menagerie_dir", type=str, required=True,
                       help="Path to Menagerie dataset directory. Should contain grades.csv (or menagerie_grades.csv) "
                            "and optionally anonymised_assignments/ with source code organized by academic year.")
    parser.add_argument("--out_file", type=str, required=True,
                       help="Output file path (will be saved as Parquet format).")
    parser.add_argument("--generate_feedback", action="store_true",
                       help="Generate feedback for QuixBugs (required for QuixBugs). Uses Mistral-7B-Instruct-v0.2.")

    args = parser.parse_args()

    print("Loading Menagerie dataset...")
    menagerie_examples = load_menagerie(args.menagerie_dir)
    print(f"Loaded {len(menagerie_examples)} examples from Menagerie")

    print("Loading QuixBugs dataset...")
    quixbugs_examples = load_quixbugs(
        generate_feedback=args.generate_feedback
    )
    print(f"Loaded {len(quixbugs_examples)} examples from QuixBugs")

    # Combine datasets
    all_examples = menagerie_examples + quixbugs_examples
    print(f"Total examples: {len(all_examples)}")

    # Always save as Parquet format
    out_file_path = Path(args.out_file)

    # Ensure .parquet extension
    if out_file_path.suffix.lower() != '.parquet':
        out_file_path = out_file_path.with_suffix('.parquet')

    # Create output directory if needed
    os.makedirs(out_file_path.parent if out_file_path.parent != Path('.') else '.', exist_ok=True)

    # Save as Parquet
    print("Saving to Parquet format...")
    dataset = Dataset.from_list(all_examples)
    dataset.to_parquet(str(out_file_path))
    print(f"Saved {len(all_examples)} examples to {out_file_path}")


if __name__ == "__main__":
    main()
