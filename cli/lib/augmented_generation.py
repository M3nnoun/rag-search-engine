from .search_utils import DATA_PATH, loud_data
from .llm import augmented_generation
from .hybrid_search import HybridSearch

def augmente_genrate(query:str,citations:bool=False):
    ## run the serach
    hybrid_search = HybridSearch(documents=loud_data(DATA_PATH))
    results=hybrid_search.rrf_search(query,60,10)
    ## run the LLM model on the results
    rag_response=augmented_generation(query,results,citations)
    ## printing the results:
    print("Search Results:")
    for _,r in results:
        tilte=r['title']
        print(f"- {tilte}")
    print("RAG Response:")
    print(rag_response)



"""
Search Results:
- We're Back! A Dinosaur's Story
- Jurassic Park
- The Lost World
- Carnosaur
- A Sound of Thunder

RAG Response:
<RESPONSE HERE>
"""

'''
dddddddd
ddddddd

'''