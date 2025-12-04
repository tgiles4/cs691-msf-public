"""
Prompts for MSF (Model-Supervised Feedback) task.
"""


class MSFTemplate:
    """Template for code feedback generation with curriculum fields."""

    system_prompt = """Assume the role of a code evaluator. Your job is to provide student feedback to their coding assignments based on the following privilege signals."""

    eot_token = "<|eot_id|>"

    # Curriculum field descriptions
    curriculum_field_descriptions = {
        "E": "Error trace: exception type, message, top 1–3 stack frames.",
        "T": "Test failure: failing test name and assertion diff.",
        "A": "Abstract Syntax Tree summary of the buggy code.",
        "R": "Runtime snapshot: key variable values at failure line."
    }

    curriculum_field_labels = {
        "E": "Error Trace",
        "T": "Test Failure",
        "A": "AST Summary",
        "R": "Runtime Snapshot"
    }

    def format_curriculum_section(self, field: str, content: str) -> str:
        """Format a curriculum field section."""
        label = self.curriculum_field_labels.get(field, field)
        desc = self.curriculum_field_descriptions.get(field, "")
        return f"[{field}] {label} ({desc}):\n{content}\n"

    def format_prompt(
        self,
        code: str,
        curriculum_fields: dict,
        active_fields: list = None,
        language: str = "python"
    ) -> str:
        """
        Format the full prompt with curriculum fields.

        Args:
            code: The buggy code
            curriculum_fields: Dict with keys E, T, A, R and their content
            active_fields: List of field keys to include (e.g., ['E', 'T', 'A', 'R'])
            language: Programming language
        """
        if active_fields is None:
            active_fields = list(curriculum_fields.keys())

        parts = [self.system_prompt]
        parts.append("\nPrivilege signals available:\n")

        # Add curriculum fields
        for field in active_fields:
            if field in curriculum_fields and curriculum_fields[field]:
                parts.append(self.format_curriculum_section(field, curriculum_fields[field]))

        parts.append(f"\nBuggy {language.capitalize()} code:\n```{language}\n{code}\n```")
        parts.append("\nProvide constructive feedback to help the student understand what's wrong WITHOUT giving them the answer or coding it for them:")

        return "\n".join(parts)

    def format_llama3_chat_template(self, message: str) -> str:
        """Format message using Llama 3 chat template."""
        return f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{message}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"

    def format_training_example(
        self,
        code: str,
        feedback: str,
        curriculum_fields: dict,
        active_fields: list = None,
        language: str = "python",
        mask_curriculum: bool = True
    ) -> tuple:
        """
        Format a training example.

        Returns:
            (input_text, output_text) tuple
        """
        prompt = self.format_prompt(code, curriculum_fields, active_fields, language)
        input_text = self.format_llama3_chat_template(prompt)
        output_text = feedback + self.eot_token

        return input_text, output_text


# Global instance
MSF_TEMPLATE = MSFTemplate()
