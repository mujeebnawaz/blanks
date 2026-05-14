import os
from openai import OpenAI
from .model import Model
import base64

class GPT(Model):
    def __init__(self, model_name: str = "gpt-5.4"):
        api_key = os.getenv("GPT")
        if not api_key:
            raise ValueError("GPT API Key is not set")

        self.client = OpenAI(api_key=api_key)
        self.model_name = model_name

    def get_response(self, prompt: str, temperature: float = 1.0 ):
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
            )
            return response

        except Exception as e:
            print(e)
            return f"Error: {e}"

    def get_text_response(self, response):
        if response.choices[0]:
            return response.choices[0].message.content.strip()