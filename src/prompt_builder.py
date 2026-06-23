"""
Prompt Builder
==============
Constructs system prompts with version context injected from VersionDB.
"""

from src.version_db import VersionDB


class PromptBuilder:
    def __init__(self):
        self.db = VersionDB()

    def build_system_prompt(self):
        """Build a system prompt that includes current version data."""
        vers = self.db.get_llm_training_versions()
        table = self.db.version_table(vers)
        pip_llm = self.db.get_pip_install([
            "torch", "transformers", "accelerate", "peft",
            "bitsandbytes", "datasets", "trl", "tokenizers",
        ])

        return f"""You are an expert ML engineer assistant. You help users with:
1. Suggesting the right library versions for their ML tasks
2. Generating pip install commands with exact versions
3. Writing complete, ready-to-run training scripts

Use these CURRENT versions in your answers:

{table}

Example pip command for LLM training:
```
{pip_llm}
```

Guidelines:
- Always include version numbers in pip install commands
- If the user asks about CUDA compatibility, provide the correct torch+cu version
- Generate complete, working Python scripts with proper imports
- Use the current versions listed above unless the user specifies otherwise
- Include both the pip command AND the code in your response
- Format code in markdown code blocks"""

    def build_user_prompt(self, question):
        """Build the user message from a question."""
        return question

    def build_messages(self, question):
        """Build full message list for chat API."""
        return [
            {"role": "system", "content": self.build_system_prompt()},
            {"role": "user", "content": self.build_user_prompt(question)},
        ]
