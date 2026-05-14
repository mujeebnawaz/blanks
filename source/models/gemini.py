import google.generativeai as genai
import os
from .model import Model

class Gemini(Model):
    def __init__(self, model_name: str = "gemini-2.5-pro"):
        api_key = os.getenv("GEMINI")
        if not api_key:
            raise ValueError("GEMINI environment variable not set")

        genai.configure(api_key=api_key)
        self.model_name = model_name
        self.model = genai.GenerativeModel(model_name)

    def get_response(self, prompt: str):
        return self.model.generate_content(
            contents=prompt
        )
    

    def get_text_response(self, response)-> str:
        if response.text:
            return response.text