import os
from abc import ABC, abstractmethod
import asyncio


class Model(ABC):

    @abstractmethod
    def get_response(self, prompt: str):
        pass

    @abstractmethod
    def get_text_response(self, response)-> str:
        pass

    @staticmethod
    async def run_blocking(fn, *args, **kwargs):
        return await asyncio.to_thread(fn, *args, **kwargs)




