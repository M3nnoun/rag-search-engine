import os
from openai import OpenAI
from dotenv import load_dotenv
from .search_utils import PROMPT_SPELL_CHECK_PATH,PROMPT_REWRITE_PATH,PROMPT_EXPAND_PATH,PROMPT_RERANK_PATH,PROMPT_AUGEMENTE_PATH,PROMPT_CITATIONS_PATH
import random
load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY"),
)

def generate_response(prompt: str) -> str:
    response = client.responses.create(
        model="nvidia/nemotron-3.5-lightning:free",
        instructions="You are a helpful assistant that provides concise and accurate answers.",
        input=prompt,
    )
    return response.output_text.strip()


## loud the prompt from the file
def load_prompt(file_path=PROMPT_SPELL_CHECK_PATH) -> str:
    with open(file_path, "r", encoding="utf-8") as file:
        prompt = file.read()
    return prompt

def enhance_query(query: str) -> str:
    prompt_template = load_prompt()
    prompt = prompt_template.replace("{query}", query)
    enhanced_query = generate_response(prompt)
    return enhanced_query
    
def refine_query(query: str) -> str:
    prompt_template = load_prompt(PROMPT_REWRITE_PATH)
    prompt = prompt_template.replace("{query}", query)
    refined_query = generate_response(prompt)
    return refined_query

def expand_query(query: str) -> str:
    prompt_template = load_prompt(PROMPT_EXPAND_PATH)
    prompt = prompt_template.replace("{query}", query)
    expanded_query = generate_response(prompt)
    return expanded_query

def rerank_result(result:dict,query: str) ->float:
    doc_title=result['title']
    doc_document=result['description']
    prompt_template = load_prompt(PROMPT_RERANK_PATH)
    prompt = prompt_template.replace("{query}", query).replace("{doc_title}", doc_title).replace("{doc_document}", doc_document)
    # rerank_score = generate_response(prompt)
    rerank_score = random.uniform(0, 1)  # Simulate a rerank score for demonstration purposes
    try:
        return float(rerank_score)
    except ValueError:
        print(f"Warning: Unable to convert rerank score '{rerank_score}' to float. Returning 0.0.")
        return 0.0


def augmented_generation(query:str,results,citation:bool=False):
    def prepare_docs(r):
        docs=''
        for id_doc,doc in r:
            docs+=f'-Id: {id_doc} /n'
            for k,v in doc.items():
                docs+=f"{k} : {v}/n"
        return docs
    
    prompt_template = load_prompt(PROMPT_AUGEMENTE_PATH)
    if citation:
        prompt_template = load_prompt(PROMPT_CITATIONS_PATH)
    prompt = prompt_template.replace("{query}", query).replace("{docs}", prepare_docs(results))
    print(prompt)
    response=generate_response(prompt=prompt)
    return response