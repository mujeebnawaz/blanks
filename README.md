# Blanks

This is the source code used for producing the experimentaion section for the Medium Article: 
[Do we really need to detect LLM-generated text?](https://mujeebn.medium.com/do-we-really-need-to-detect-llm-generated-text-8bc847dca251)

## Requirements

### System

- Unix shell is required.
- [Docker](https://docs.docker.com/get-docker/) `>= 4.54.0`


### API keys

API Keys are required for the models that will be used as evaluators.

`.env` should be added under the `source` to house the API Keys as follows:

```bash
GPT=""           
CLAUDE=""    
GEMINI=""     
```

### Datasets

Dataset is a requirement for running the experiments. Two types of datasets are required. 
1. AI generated texts
2. Human written texts

Both of these should seperately exist under `/dataset` directory. 

#### Dataset Format
Each dataset should be in `json` format with following properties. 
```{"text": "", "category": "" }```

Since it's all based on `pandas`, Kaggle datasets can be used so long they have labels for AI or Human. See `main.py:86` 


## Usage

1. Clone this repository and open a terminal in the cloned directory. 
2. Run `./docker-init.sh`. This should create a container and install all the dependencies. 
3. Run `python main.py` to start the experimentation. 

### Parameters

`main.py` can be parameterised using the following parameters.

| Parameter | Definitions |
|---|---|
| `sample_size` | Number of articles drawn from each source dataset per run. |
| `number_of_blanks` | Descides how many words to mask in a given piece of text. |
| `max_words` | Imposes a word limit on a given piece of text.  |

Following are the parameters that allows picking the distinct policies for creating the prompt. All the policies are located under `./source/heuristics.py`
| Policy | Definitions |
|---|---|
| `masking` | Decides which type of words to mask in a given text. I.e., nouns, pronouns etc.  |
| `tokeniser` | Decideds how to divide a given piece of text into tokens. |
| `eval_policy` | Evaluation policy measures and computes a score on how good or bad a model did on any given piece of text.|
| `skip_lead_sentences` | Allows to skip the sentences. I.e., if this parameter is set to 3, masking will start after 3 sentences. |
| `ai_source` | Filename of the AI-generated dataset. |
| `human_source` | Filename for human written dataset. |


### Example

Following can be configured in `main.py`.

```
sample_size = 20
masking = masking_p_high_entropy
tokeniser = split_with_punctuation
number_of_blanks = 5
max_words = 50
eval_policy = evaluation_p_2
```

To start the experiments: 
`python main.py`


### Additonal Notes

Some of the code and notes in each experiment is generated using `Claude Opus 4.7`. Each script and method that has been generated using AI should have a comment on top of it.
