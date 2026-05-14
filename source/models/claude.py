import anthropic
import os
from .model import Model

class Claude(Model):
    def __init__(self, model_name: str = "claude-opus-4-6"):
        api_key = os.getenv("CLAUDE")
        if not api_key:
            raise ValueError("CLAUDE environment variable not set")
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model_name = model_name

    def get_response(self, prompt: str, max_tokens: int = 1024) -> tuple:
        response = self.client.messages.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens
        )
        return response

    def get_text_response(self, response):
        if hasattr(response, "content") and response.content:
            first = response.content[0]

            if hasattr(first, "text"):
                return first.text
        return ""