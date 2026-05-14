# This script is partially written by Claude Opus 4.6.

import re
import random
import nltk
import tiktoken
from collections import Counter

try:
    from wordfreq import zipf_frequency
except ImportError:
    zipf_frequency = None

# Choose encoding used by GPT-3.5 / GPT-4
encoding = tiktoken.get_encoding("cl100k_base")

# Download the model for POS tagging. 
# nltk.download('averaged_perceptron_tagger_eng', quiet=True)

"""
Tokeniser policies 
"""
def gpt_tokenize(text):
    token_ids = encoding.encode(text)
    tokens = [encoding.decode([tid]) for tid in token_ids]
    return tokens


def split_with_punctuation(text):
    # Remove the line breaks.
    text.replace("\n", " ") 
    return re.findall(r"\w+|[^\w\s]", text)

def is_valid_word(token: str) -> bool:
    return any(c.isalnum() for c in token)

"""
Masking policies, requires nltk.
"""
def masking_p(tokens: list, types: set[str] = {"NN", "NNS", "NNP", "NNPS", "VB", "VBD", "VBG", "VBN", "VBP", "VBZ", "JJ", "JJR", "JJS", "RB", "RBR", "RBS"} ) -> list[tuple[int, str]]:
    # Count occurrences
    counts = Counter(tokens)

    # POS tagging
    tagged_tokens = nltk.pos_tag(tokens)

    # Filter tokens (appear once + correct POS)
    masked = [
        (index, token)
        for index, (token, tag) in enumerate(tagged_tokens)
        if counts[token] == 1 
        and tag in types
        and is_valid_word(token)
    ]

    # Shuffle results
    # random.shuffle(masked)

    return masked

def masking_p_high_entropy(
    tokens: list,
    types: set[str] = {"NN", "NNS", "NNP", "NNPS", "VB", "VBD", "VBG",
                       "VBN", "VBP", "VBZ", "JJ", "JJR", "JJS",
                       "RB", "RBR", "RBS"},
    max_zipf: float = 4.5,
) -> list[tuple[int, str]]:
    """
    Like masking_p, but additionally restricts to *low-frequency* (i.e. high
    per-token entropy) words using wordfreq's Zipf scale.

    Zipf scale (log10 frequency per billion words):
        7+ : ultra-common (the, of, and)
        5–6: common (people, world, work)
        4–5: moderately rare (telescope, audacity, hospital)
        <4 : rare / specialist
        0  : not in the corpus

    With max_zipf=4.5, we keep words at Zipf < 4.5 — roughly the bottom of the
    common-word band and below. These positions are harder to predict from
    context, so the AI-vs-Human signal lives here.
    """
    if zipf_frequency is None:
        raise RuntimeError(
            "wordfreq not installed. Add 'wordfreq' to requirements.txt and "
            "rebuild the container."
        )

    counts = Counter(tokens)
    tagged = nltk.pos_tag(tokens)

    masked = []
    for index, (token, tag) in enumerate(tagged):
        if counts[token] != 1:
            continue
        if tag not in types:
            continue
        if not is_valid_word(token):
            continue
        zipf = zipf_frequency(token.lower(), "en")
        # zipf == 0 means "not in corpus" — could be a typo or proper noun;
        # we keep them since they are by definition unpredictable.
        if zipf == 0 or zipf < max_zipf:
            masked.append((index, token))

    return masked


"""
Evaluator Policy
- This should always return a score.
"""
def evaluation_p_1(original: str, predicted: str, masked_indices: list[int], tokenizer) -> float:
    if not masked_indices:
        return 0.0
    
    original_tokens = tokenizer(original)
    predicted_tokens = tokenizer(predicted)

    correct = 0

    for i in masked_indices:
        # if index doesn't exist in predicted → it's wrong
        if i >= len(predicted_tokens):
            continue
        if original_tokens[i] == predicted_tokens[i]:
            correct += 1

    return correct / len(masked_indices)


def evaluation_p_2(original: str, predicted: str, masked_indices: list[int], tokenizer) -> float:
    if not masked_indices:
        return 0.0

    original_tokens = tokenizer(original)
    predicted_tokens = tokenizer(predicted)
    predicted_set = set(predicted_tokens)  # O(1) lookup, deduplicates automatically

    score = 0
    for i in masked_indices:
        if i >= len(original_tokens):
            continue
        if original_tokens[i] in predicted_set:
            score += 1

    return score / len(masked_indices)
