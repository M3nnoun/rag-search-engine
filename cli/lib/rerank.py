import json

from sentence_transformers import CrossEncoder

from .llm import generate_response, load_prompt
from .search_utils import PROMPT_RERANK_PATH,PROMPT_RERANK_BATCH_PATH
import random


def rerank_result(result:dict,query: str) ->float:
    doc_title=result['title']
    doc_document=result['description']
    prompt_template = load_prompt(PROMPT_RERANK_PATH)
    prompt = prompt_template.replace("{query}", query).replace("{doc_title}", doc_title).replace("{doc_document}", doc_document)
    try:
        rerank_score = generate_response(prompt)
        return float(rerank_score)
    except ValueError:
        rerank_score = generate_response(prompt)
        rerank_score = random.uniform(0, 1)  # Simulate a rerank score for demonstration purposes
    try:
        return float(rerank_score)
    except ValueError:
        print(f"Warning: Unable to convert rerank score '{rerank_score}' to float. Returning 0.0.")
        return 0.0

def doc_to_string(id,doc:dict)->str:
    return f"Id: {id}, Title: {doc['title']}\nDescription: {doc['description']}\n"

def rerank_result_batch(results:list[tuple],query: str) :
    results_top=results[:2]
    prompt_template = load_prompt(PROMPT_RERANK_BATCH_PATH)
    ## documnet strings
    documents_string="\n\n".join([doc_to_string(doc[0], doc[1]) for doc in results_top])
    prompt = prompt_template.replace("{query}", query).replace("{doc_list_str}", documents_string)
    print("<<<<<<<< the prompt for batch re-ranking >>>>>>")
    print(prompt)
    ranked_ids = generate_response(prompt)
    if isinstance(ranked_ids, str):
        ranked_ids = json.loads(ranked_ids)
    print("<<<<<<<< the generated response for batch re-ranking >>>>>>")

    for id,r in results_top:
        r['re_rank']=(ranked_ids.index(id)+1) if id in ranked_ids else len(ranked_ids)
    return results_top


def rerank_result_cross_encoder(result:dict,query: str) ->float:
    pairs=[]
    for id,doc in result:
        pairs.append([query, f"{doc.get('title', '')} - {doc.get('description', '')}"])
    cross_encoder = CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2")
    scores = cross_encoder.predict(pairs)
    for indx,doc in enumerate(result):
        doc[1]['cross_encoder_score']=scores[indx]
    return sorted(result,key=lambda x:x[1]['cross_encoder_score'],reverse=True)


        

