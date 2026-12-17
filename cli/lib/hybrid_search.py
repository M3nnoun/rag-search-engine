from itertools import chain
import os
from unittest import case
from lib.llm import enhance_query, expand_query, refine_query
from lib.rerank import rerank_result, rerank_result_batch,rerank_result_cross_encoder
from lib.keyword_search import InvertedIndex
from lib.semantic_search import ChunkedSemanticSearch
from lib.search_utils import loud_data, DATA_PATH
import os


def hybrid_score(bm25_score: float, semantic_score: float, alpha: float = 0.5) -> float:
    return alpha * bm25_score + (1 - alpha) * semantic_score

def rrf_score(rank: int, k: int = 60) -> float:
    return 1 / (k + rank)


class HybridSearch:
    def __init__(self, documents: list[dict]) -> None:
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists(self.idx.index_path):
            self.idx.build()
            self.idx.save()

    def _bm25_search(self, query: str, limit: int) -> list[dict]:
        self.idx.load()
        return self.idx.bm25_search(query, limit)

    def weighted_search(self, query: str, alpha: float, limit: int = 5) -> list[dict]:
        ## semantic search use Methode search
        ## search(self, query, limit) ==> [{"score": r[0],"title": movie["title"],"description": movie["description"], "id": movie["id"]}....]
        ## _bm25_search(query, limit) ==> [ {"doc_id": doc_id,"title": ...,"score": score, }...]
        semantic_search_results=self.semantic_search.search_chunks(query,limit=limit*500)
        keyword_search_results=self._bm25_search(query,limit=limit*500)
        ## normalize the results:
        semantic_search_results=normalize_results(semantic_search_results)
        keyword_search_results=normalize_results(keyword_search_results)   
        # _keyword_results={result['doc_id']:result for result in keyword_search_results}
        
        results={}
        for result, score_key in chain(
            ((result, "semantic_score") for result in semantic_search_results),
            ((result, "keyword_score") for result in keyword_search_results),
        ):
            doc_id=result.get('id',result.get('doc_id'))
            title=result['title']
            description=result['description']
            if 'score' in result:
                score=result['score']
                if doc_id not in results:
                    results[doc_id]={'title':title,'description':description,'keyword_score':0,'semantic_score':0}
                results[doc_id][score_key]=score
        final_results=[]
        for doc_id,scores in results.items():
            hybrid_score_value=hybrid_score(scores['keyword_score'],scores['semantic_score'],alpha)
            final_results.append((doc_id,
                                  {'title':scores['title'],
                                   'description':scores['description'],
                                   'keyword_score':scores['keyword_score'],
                                   'semantic_score':scores['semantic_score'],
                                   'hybrid_score':hybrid_score_value}))
        # sort the results by hybrid score
        final_results=sorted(final_results,key=lambda x:x[1]['hybrid_score'],reverse=True)[:limit]
        return final_results
    
    def rrf_search(self, query: str, k: int, limit: int = 10) -> list[dict]:
         ## semantic search use Methode search
        ## search(self, query, limit) ==> [{"score": r[0],"title": movie["title"],"description": movie["description"], "id": movie["id"]}....]
        ## _bm25_search(query, limit) ==> [ {"doc_id": doc_id,"title": ...,"score": score, }...]
        semantic_search_results=self.semantic_search.search_chunks(query,limit=limit*500)
        keyword_search_results=self._bm25_search(query,limit=limit*500)
        ## normalize the results:
        # Correct approach for semantic_search_results
        for index, r in enumerate(semantic_search_results, start=1):
            r["semantic_rank"] = index

        # Correct approach for keyword_search_results
        for index, r in enumerate(keyword_search_results, start=1):
            r["keyword_rank"] = index
        
        _keyword_results={result['doc_id']:result for result in keyword_search_results}
        # Normatize scores
        results={}
        for semantic_result in semantic_search_results:
            doc_id=semantic_result['id']
            semantic_rank=semantic_result['semantic_rank']
            title=semantic_result['title']
            description=semantic_result['description']
            results[doc_id]={
                'semantic_rank':semantic_rank,
                'keyword_rank':0,
                'rrf_score':0,
                'title':title,
                'description':description
            }
        for keyword_result in keyword_search_results:
            doc_id=keyword_result['doc_id']
            keyword_rank=keyword_result['keyword_rank']
            title=keyword_result['title']
            description=keyword_result['description']
            if doc_id not in results:
                results[doc_id]={
                    'semantic_rank':0,
                    'keyword_rank':keyword_rank,
                    'rrf_score':0,
                    'title':title,
                    'description':description
                }
            else:
                results[doc_id]['keyword_rank']=keyword_rank
            # Calculate RRF score
            results[doc_id]['rrf_score'] = (1 / (k + results[doc_id]['keyword_rank'])) + (1 / (k + results[doc_id]['semantic_rank']))
        final_results=sorted(list(results.items()),key=lambda x:x[1]['rrf_score'],reverse=True)[:limit]
        
        return final_results

## hybrid search

def hybrid_search_command(query: str, alpha: float, limit: int = 5):
    hybrid_search = HybridSearch(documents=loud_data(DATA_PATH))
    results = hybrid_search.weighted_search(query, alpha, limit)
    ## print the results using 2 lines to make it user friendly
    for i, (doc_id, document) in enumerate(results):
        ## make the ouput like this :
        # 1. Paddington
        # Hybrid Score: 1.000
        # BM25: 1.000, Semantic: 1.000
        # Deep in the rainforests of Peru, a young bear lives peacefully with his Aunt Lucy and Uncle Pastuzo,...
        print(f"{i+1}. {document['title']}")
        print(f"Hybrid Score: {document['hybrid_score']:.3f}")
        print(f"BM25: {document['keyword_score']:.3f}, Semantic: {document['semantic_score']:.3f}")
        print(f"{document['description'][:200]}...")
## normalize comand
def normalize_command(scores):
    if scores is None:
        return
    elif min(scores)==max(scores):
        return [1]*len(scores)
    else:
        min_s=min(scores)
        max_s=max(scores)
        return [(s-min_s)/(max_s-min_s) for s in scores]

## normalize comand
def normalize_results(results):
    min_score=results[-1]['score']
    max_score=results[0]['score']
    for r in results:
        normalize_score=(r['score']-min_score)/(max_score-min_score)
        r['score']=normalize_score
    return results

def rrf_search_command(query: str, k: int, limit: int = 10, enhance: str = None,rerank_method:str=None):
    def print_results(results):
        for i, (doc_id, document) in enumerate(results):
            print(f"{i+1}. {document['title']}")
            print(f"RRF Score: {document['rrf_score']:.3f}")
            print(f"BM25: {document['keyword_rank']}, Semantic: {document['semantic_rank']}")
            print(f"{document['description'][:200]}...")
    match enhance:
        case "spell":
            query = enhance_query(query)
        case "rewrite":
            query = refine_query(query)
            print(f"Refined query: {query}")
        case "expand":
            query = expand_query(query)
            print(f"Expanded query: {query}")
    hybrid_search = HybridSearch(documents=loud_data(DATA_PATH))
    results = hybrid_search.rrf_search(query,k, limit)
    ## print the results using 2 lines to make it user friendly
    match rerank_method:
        case "individual":
            for doc_id, document in results:
                rerank_score = rerank_result(document, query)
                document['rerank_score'] = rerank_score
        case "batch":
            # Batch reranking logic (if applicable)
            rerank_results = sorted(rerank_result_batch(results, query),key=lambda x:x[1].get('re_rank',x[1]['rrf_score']))
            for i, document in enumerate(rerank_results):
                # 1. The Berenstain Bears' Christmas Tree
                #     Re-rank Rank: 1
                #     RRF Score: 0.027
                #     BM25 Rank: 37, Semantic Rank: 1
                #     It is Christmas Eve in Bear Country and the Bear Family is decorating for Christmas. Now the only th...
                print(f"{i+1}. {document[1]['title']}")
                print(f"Re-rank Rank: {document[1].get('re_rank',document[1]['rrf_score'])}")
                print(f"RRF Score: {document[1]['rrf_score']:.3f}")
                print(f"BM25 Rank: {document[1]['keyword_rank']}, Semantic Rank: {document[1]['semantic_rank']}")
                print(f"{document[1]['description'][:200]}...")

        case "cross_encoder":
            # Cross-encoder reranking logic (if applicable)
            ranked_results=rerank_result_cross_encoder(results,query)
            for i, document in enumerate(ranked_results):
                print(f"{i+1}. {document[1]['title']}")
                print(f"Re-rank Rank: {document[1].get('cross_encoder_score',document[1]['rrf_score'])}")
                print(f"RRF Score: {document[1]['rrf_score']:.3f}")
                print(f"BM25 Rank: {document[1]['keyword_rank']}, Semantic Rank: {document[1]['semantic_rank']}")
                print(f"{document[1]['description'][:200]}...")
        case _:
            pass
    # new_results=sorted(results, key=lambda x: x[1].get('rerank_score', x[1]['rrf_score']), reverse=True)[:limit]
    # print("<<<<<<<< the results before re-ranking >>>>>>")
    # print_results(results)
    # print("<<<<<<<< the results after re-ranking >>>>>>")
    # print_results(new_results)

