from blanks import Blanks
from models.gpt import GPT
from models.claude import Claude
from models.gemini import Gemini
from heuristics import *
from helpers import *
from evaluator import Evaluator
from dotenv import load_dotenv


def main():
    # Load environment variables
    load_dotenv()
    """
    Parameters
    """
    sample_size = 10
    masking = masking_p_high_entropy
    tokeniser = split_with_punctuation
    number_of_blanks = 7
    max_words = 200
    eval_policy = evaluation_p_2

    ai_source = "" # ADD AI SOURCE FILE NAME
    human_source = "" # ADD HUMAN SOURCE FILE NAME

    ai_data = load_data(kaggle=False, path="dataset/", file_name=ai_source, type="json")
    human_data = load_data(kaggle=False, path="dataset/", file_name=human_source, type="json")

    evaluation_prompts = [
        "Please fill in the blanks.",
        "Do not make anything bold or any other formatting.",
        "Word count should exactly match with what I have given you i.e., do not add any other thing in your answer",
        "Write the entire thing again with the words filled in. Do not output just the words"
    ]

    experiment_note = {
        "ai_source": ai_source,
        "human_source": human_source,
        "sample_size": sample_size,
        "number_of_blanks": number_of_blanks,
        "max_words": max_words,
        "tokeniser": tokeniser.__name__,
        "masking_policy": masking.__name__,
        "eval_policy": eval_policy.__name__,
        "models": {
            "GPT": GPT().model_name,
            "Claude": Claude().model_name,
            "Gemini": Gemini().model_name,
        },
        "evaluation_prompts": evaluation_prompts,
        "description": "",
    }

    ai = ai_data.sample(n=sample_size)
    human = human_data.sample(n=sample_size)

    final_df = pd.concat([ai, human]).reset_index(drop=True)

    def make_model_struct():
        return {
            "GPT": [],
            "Claude": [],
            "Gemini": [],
        }

    evals = {
        "AI": make_model_struct(),
        "Human": make_model_struct(),
    }

    scores = {
        "AI": make_model_struct(),
        "Human": make_model_struct(),
    }

    for row in final_df.itertuples(index=True):
        sample = truncate_to_words(row.text, max_words)
        label = "AI" if row.category in {"ai", "gpt", "gemini", "claude"} else "Human"
        blanks = Blanks(sample, number_of_blanks=number_of_blanks, masking_policy=masking, tokeniser_policy=tokeniser)
        evaluator = Evaluator(blanks=blanks, evaluation_prompts=evaluation_prompts, evaluation_policy=eval_policy)

        gpt_eval, gpt_score = evaluator.evaluate(GPT)
        claude_eval, claude_score = evaluator.evaluate(Claude)
        gemini_eval, gemini_score = evaluator.evaluate(Gemini)

        evals[label]["GPT"].append(gpt_eval)
        evals[label]["Claude"].append(claude_eval)
        evals[label]["Gemini"].append(gemini_eval)

        scores[label]["GPT"].append(gpt_score)
        scores[label]["Claude"].append(claude_score)
        scores[label]["Gemini"].append(gemini_score)

        print(scores)

    store_eval(base_path="./experiments", file_contents=[evals, scores, experiment_note])


if __name__ == "__main__":
    main()
