from blanks import Blanks
from models.model import Model
from heuristics import *
import json
import datetime
import uuid
from helpers import store_eval


class Evaluator:
    def __init__(
            self, 
            blanks: Blanks, 
            evaluation_prompts: list,
            evaluation_policy: callable = evaluation_p_1
        ):
        self.blanks = blanks 
        self.evaulation_prompts = " ".join(evaluation_prompts)
        self.evaluation_policy = evaluation_policy
        self.blanked, self.selected_indexes, self.selected_words = self.blanks.generate()

    def generate_eval_entry(self):
        entry = {
            "id": str(uuid.uuid4().hex[:4]),
            "model_id": self.model_in_use,
            "timestamp": datetime.datetime.now().isoformat(),
            "source_text": self.blanks.text,
            "masked_text": self.blanked,
            "predicted": self.text_response, 
            "selected_words": self.selected_words,
            "eval": self.eval
        }
        return entry
        
    def evaluate(self, model: Model):
        model_input = self.blanked + " " + self.evaulation_prompts
        model = model()
        response = model.get_response(prompt=model_input)
        self.text_response = model.get_text_response(response)
        self.model_in_use = model.model_name
        if response:
            self.eval = self.evaluation_policy(self.blanks.text, self.text_response, self.selected_indexes, self.blanks.tokeniser_policy)

        return (self.generate_eval_entry(), self.eval)
        
