# This script is partially written by Claude Opus 4.6.

import matplotlib.pyplot as plt
import pandas as pd
import kagglehub
import os 
import random
import json
import numpy as np
                    
def plot_by_label(scores, label, title_prefix="Model Scores", path="."):

    data = scores[label]

    plt.figure(figsize=(8,5))

    # Styling per model
    styles = {
        "GPT": {"linestyle": "-", "marker": "o"},
        "Claude": {"linestyle": "--", "marker": "s"},
        "Gemini": {"linestyle": ":", "marker": "d"},
    }

    jitter = 0.01  # small noise to avoid overlap

    for model, scores in data.items():

        jittered_scores = [s + random.uniform(-jitter, jitter) for s in scores]

        plt.plot(
            range(len(jittered_scores)),
            jittered_scores,
            label=model,
            linestyle=styles.get(model, {}).get("linestyle", "-"),
            marker=styles.get(model, {}).get("marker", "o"),
        )

    plt.title(f"{title_prefix} - {label}")
    plt.xlabel("Sample")
    plt.ylabel("Score")

    if data:
        plt.ylim(0, 1)
        plt.yticks(np.arange(0, 1.1, 0.1))

    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    plt.savefig(f"{path+'/'+label.lower()}_scores.png")
    plt.close()

def compute_avg_scores():
    with open("experiments/9/scores.json", "r") as f:
        evals = json.load(f)

    avg_scores = {}

    for label, models in evals.items():
        all_scores = []

        for scores in models.values():
            all_scores.extend(scores)  

        if all_scores:
            avg_scores[label] = sum(all_scores) / len(all_scores)
        else:
            avg_scores[label] = 0

    print(avg_scores)

def load_data(kaggle=False, path='', file_name='', type="csv"):
    if kaggle:
        if not path or not file_name:
            return

        download_path = kagglehub.dataset_download(path)
        csv_path = os.path.join(download_path, file_name)
        return pd.read_csv(csv_path)
    else:
        if type == "json":
            return pd.read_json(os.path.join(path, file_name))
        if type == "csv":
            return pd.read_csv(os.path.join(path, file_name))


def truncate_to_words(text: str, max_words: int) -> str:
    """Truncate text at the boundary AFTER the Nth word, preserving the
    original whitespace and punctuation between words. Never splits a
    word mid-character. If the text has fewer than max_words words,
    returns it unchanged."""
    if not text or max_words <= 0:
        return ""

    word_count = 0
    in_word = False
    cut_index = len(text)

    for i, ch in enumerate(text):
        if ch.isalnum() or ch == "'":
            if not in_word:
                word_count += 1
                if word_count > max_words:
                    cut_index = i
                    break
                in_word = True
        else:
            in_word = False

    return text[:cut_index].rstrip()


def build_experiment_note(params: dict) -> str:
    """Render an experiment-config dict as a human-readable note."""
    from datetime import datetime

    lines = []
    lines.append(f"timestamp: {datetime.now().isoformat(timespec='seconds')}")
    lines.append("")
    lines.append("=== sample ===")
    lines.append(f"  sample_size:  {params.get('sample_size', '?')} per class")
    lines.append("")
    lines.append("=== blanks config ===")
    lines.append(f"  number_of_blanks: {params.get('number_of_blanks', '?')}")
    lines.append(f"  max_chars:        {params.get('max_chars', '?')}")
    lines.append(f"  tokeniser:        {params.get('tokeniser', '?')}")
    lines.append(f"  masking_policy:   {params.get('masking_policy', '?')}")
    lines.append(f"  eval_policy:      {params.get('eval_policy', '?')}")
    lines.append("")
    lines.append("=== evaluator models ===")
    for name, model_id in (params.get("models") or {}).items():
        lines.append(f"  {name}: {model_id}")
    lines.append("")
    lines.append("=== evaluation prompts ===")
    for p in params.get("evaluation_prompts", []):
        lines.append(f"  - {p}")
    notes_extra = params.get("description")
    if notes_extra:
        lines.append("")
        lines.append("=== description ===")
        lines.append(notes_extra)
    return "\n".join(lines) + "\n"


def store_eval(base_path=".", file_contents=[], render_charts: bool = True):
    """Save an experiment to a new numbered folder under base_path. If
    render_charts is True (default), also generate the combined SE + ROC
    PNG via generate_combined_se_roc.render_experiment."""
    if not file_contents:
        return None

    items = os.listdir(base_path)

    numbered_folders = [
        int(name) for name in items
        if name.isdigit() and os.path.isdir(os.path.join(base_path, name))
    ]

    next_number = max(numbered_folders, default=0) + 1

    new_folder_path = os.path.join(base_path, str(next_number))
    os.makedirs(new_folder_path, exist_ok=True)

    with open(os.path.join(new_folder_path, 'evals.json'), "w") as f:
        json.dump(file_contents[0], f)

    with open(os.path.join(new_folder_path, 'scores.json'), "w") as f:
        json.dump(file_contents[1], f)

    note = file_contents[2]
    note_text = build_experiment_note(note) if isinstance(note, dict) else str(note)
    with open(os.path.join(new_folder_path, 'note.txt'), "w") as f:
        f.write(note_text)

    print(f"saved experiment {next_number} to {new_folder_path}")

    if render_charts:
        try:
            # Local import so importing helpers doesn't drag matplotlib in
            from pathlib import Path
            from generate_combined_se_roc import render_experiment
            render_experiment(Path(new_folder_path))
        except Exception as exc:
            print(f"  chart generation skipped: {exc}")

    return new_folder_path