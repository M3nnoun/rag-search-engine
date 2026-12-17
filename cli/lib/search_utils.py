import json
from pathlib import Path

ROOT_FOLDER=Path(__file__).resolve().parents[2]
## get the data folder
DATA_PATH=ROOT_FOLDER / "data"/"movies.json"
STOP_WORDS_PATH= ROOT_FOLDER / "data"/"stopwords.txt"
PROMPT_SPELL_CHECK_PATH= ROOT_FOLDER/'cli'/'lib'/'prompts'/'spelling.md'
PROMPT_REWRITE_PATH= ROOT_FOLDER/'cli'/'lib'/'prompts'/'rewriting.md'
PROMPT_EXPAND_PATH= ROOT_FOLDER/'cli'/'lib'/'prompts'/'expanding.md'
PROMPT_RERANK_PATH= ROOT_FOLDER/'cli'/'lib'/'prompts'/'rerank_individual.md'
PROMPT_RERANK_BATCH_PATH= ROOT_FOLDER/'cli'/'lib'/'prompts'/'rerank_batch.md'
PROMPT_AUGEMENTE_PATH= ROOT_FOLDER/'cli'/'lib'/'prompts'/'augemente.md'
PROMPT_CITATIONS_PATH= ROOT_FOLDER/'cli'/'lib'/'prompts'/'citations.md'
def loud_data(file_path):
    with open(file_path,"r",encoding="utf-8") as file:
        data=json.load(file)
        return data['movies']

def loud_stop_words(file_path=STOP_WORDS_PATH):
    with open(file_path,"r",encoding="utf-8") as file:
        content=file.read()
        return content.split("\n")
