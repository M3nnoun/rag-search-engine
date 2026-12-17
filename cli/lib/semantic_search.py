from collections import defaultdict

from sentence_transformers import SentenceTransformer
from lib.search_utils import loud_data,DATA_PATH
import numpy as np
import os
from math import ceil
import re
import json
class SemanticSearch:
    def __init__(self,model="all-MiniLM-L6-v2"):
        self.model=SentenceTransformer(model,device="cpu")
        self.embeddings=None
        self.documents=None
        self.document_map={}

    def generate_embedding(self, text):
        # Fix: reject whitespace-only strings as well as empty text.
        if not text or (isinstance(text, str) and not text.strip()):
            raise ValueError('please the text is empty')
        return self.model.encode(text,show_progress_bar=True)


    def build_embeddings(self, documents):
        self.documents=documents
        movies_strings=[]
        for doc in documents:
            self.document_map[doc['id']]=doc
            movies_strings.append(f"{doc['title']}: {doc['description']}")
        self.embeddings=self.generate_embedding(movies_strings)
        self.save_embeddings()
        return self.embeddings

    def load_or_create_embeddings(self, documents):
        # Fix: use an absolute cache path so loading and saving work outside the project root.
        cash_embedding_path=os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "cache", "movie_embeddings.npy")
        )
        if not os.path.isfile(cash_embedding_path):
            self.build_embeddings(documents)
        else:
            self.embeddings=self.load_embeddings(cash_embedding_path)
            # Fix: rebuild when the cached embedding count does not match the documents.
            if len(self.embeddings)!=len(documents):
                self.build_embeddings(documents)
        self.documents=documents
        for doc in documents:
            self.document_map[doc['id']]=doc
        return self.embeddings

    def save_embeddings(self):
        # Fix: create the cache directory before saving the embedding file.
        cash_embedding_path=os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "cache", "movie_embeddings.npy")
        )
        os.makedirs(os.path.dirname(cash_embedding_path), exist_ok=True)
        np.save(cash_embedding_path, self.embeddings)

    def load_embeddings(self, path=None):
        # Fix: accept and use the cache path passed by load_or_create_embeddings.
        if path is None:
            path=os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "..", "cache", "movie_embeddings.npy")
            )
        self.embeddings=np.load(path)
        return self.embeddings
    
    def search(self, query, limit):
        if self.load_or_create_embeddings(loud_data(DATA_PATH)) is None:
            raise ValueError("No embeddings loaded. Call `load_or_create_embeddings` first.")
        embedding_query=self.generate_embedding(query)
        documents_embedding=self.embeddings

        similarity_score_doc=[]
        for i in range(len(documents_embedding)):
            similarity_score_doc.append((cosine_similarity(documents_embedding[i],embedding_query),self.documents[i]['id']))
        # Sort descending (highest similarity first)
        sorted_results = sorted(similarity_score_doc, key=lambda x: x[0], reverse=True)
        final_results=[]
        # print(sorted_results[0][1])
        # print(self.document_map.keys())
        for r in sorted_results[:limit]:
            movie = self.document_map[r[1]]
            final_results.append({
                "score": r[0],
                "title": movie["title"],
                "description": movie["description"],
                "id": movie["id"],
            })
        return final_results

## commands
def semantic_search(query, limit):  
    semantic_search=SemanticSearch()
    results=semantic_search.search(query,limit)
    for i,r in enumerate(results):
        print(f"{i+1}. {r['title']} (score: {r['score']}) Id: {r['id']}" )
        print(r['description'][:200]+"...")
        print()
    
def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)

def verify_embeddings():
    semantic_search=SemanticSearch()
    documents=loud_data(DATA_PATH)
    embeddings=semantic_search.load_or_create_embeddings(documents)
    print(f"Number of docs:   {len(documents)}")
    print(
        f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions"
    )

def embed_query_text(query):
    semantic_search=SemanticSearch()
    embedding=semantic_search.generate_embedding(query)
    print(f"Query: {query}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Shape: {embedding.shape}")
    # semantic_search.load_embeddings()
    # print(semantic_search.embeddings.shape)
    semantic_search.documents=loud_data(DATA_PATH)
    print(semantic_search.documents[0])

def verify_model():
    # Fix: correct the misspelled sample text.
    semantic_search=SemanticSearch()
    print(f"Model loaded: {semantic_search.model}")
    print(semantic_search.model.encode("Hello from here")[0])
    print(f"Max sequence length: {semantic_search.model.max_seq_length}")

def embed_text(text):
    #create a model instance:
    semantic_search=SemanticSearch()
    embedding=semantic_search.generate_embedding(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")

def chunk_text_fixed(text:str,chunk_size:int=200,overlap=20)->list[str]:
    chunks=[]
    start_from=0
    overlap_by=ceil(overlap*chunk_size/100)
    words=text.split()
    # words_len=[]
    # # ##maps words ,whit the total of carcters
    # last_len=0
    # for word in words:
    #     words_len.append(last_len+len(word))
    #     last_len=len(word)

    # while True:
    #     ##adding firt
    #     chunks.append()
    for end_chunk in range(0,len(words),chunk_size):
        if start_from==0:
            chunks.append(" ".join(words[start_from:end_chunk]))
            start_from=end_chunk
            continue
        chunks.append(" ".join(words[start_from-overlap_by:end_chunk]))
        start_from=end_chunk
    chunks.append(" ".join(words[start_from:]))
    return chunks


def chunk_text_semantic(text:str,max_chunk_size:int=200,overlap=20)->list[str]:
    text=text.strip()
    if not text:
        return []
    chunks=[]
    sentences=re.split(r"(?<=[.!?])\s+", text)
    if len(sentences)==1 and sentences[0].endswith(('.', '!', '?')):
        sentences=re.split(r"(?<=[.!?])\s+", text)
    sentences=[s for s in sentences if s.strip()]
    for i in range(0,len(sentences),max_chunk_size):
        chunks.append(" ".join(sentences[i:i+max_chunk_size]))
    return chunks

def semantic_chunk_command(text:str,max_chunk_size:int=200,overlap=20):
    print(f"Chunking {len(text)} characters")
    for i,chunk in enumerate(chunk_text_semantic(text, max_chunk_size,overlap)):
        print(f"{i+1}. {chunk}")



class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        super().__init__(model_name)
        self.chunk_embeddings =None
        self.chunk_metadata = []
        self.embeddings_path='cache/chunk_embeddings.npy'
        self.metadata_path='cache/chunk_metadata.json'

    def build_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents=documents
        all_chunks=[]
        for i, doc in enumerate(documents):
            if doc['description'] is None:
                continue
            ## chunk and enbede
            chunks=chunk_text_semantic(doc['description'],4,1)
            for index,chunk in enumerate(chunks):
                all_chunks.append(chunk)
                self.chunk_metadata.append(
                    {
                        'movie_idx': i  ,
                        'chunk_idx': index,
                        'total_chunks': len(chunks)
                    }
                )
        self.chunk_embeddings=self.model.encode(all_chunks,show_progress_bar=True)
        ## saviing the results
        self.save_cache()
        return self.chunk_embeddings
   
    def load_or_create_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        ##try to loud:
        self.documents=documents
        for doc in documents:
            self.document_map[doc['id']]=doc
        if self.load_cache():
            return self.chunk_embeddings
        else:
            return self.build_chunk_embeddings(documents)
            
    def search_chunks(self, query: str, limit: int = 10):
        if self.chunk_embeddings is None:
            raise ValueError("No embeddings loaded. Call `build_chunk_embeddings` first.")
        embedding_query=super().generate_embedding(query)
        chunks_embeddings=self.chunk_embeddings

        similarity_score_chunk=[]
        movies_score=defaultdict(lambda: 0)
        for i in range(len(chunks_embeddings)):
            score=cosine_similarity(chunks_embeddings[i],embedding_query)
            movie_indx=self.chunk_metadata[i]['movie_idx']
            similarity_score_chunk.append({    
            'chunk_idx': i,
            'movie_idx': movie_indx,
            'score':score 
            })
            movies_score[movie_indx]=max(movies_score[movie_indx],score)
        # Sort descending (highest similarity first)
        sorted_results = sorted(movies_score.items(), key=lambda x: x[1], reverse=True)
        final_results=[]
        # print(sorted_results[0][1])
        # print(self.document_map.keys())
        for r, score in sorted_results:
            # print(r)
            # print(f"movie idx: {r['movie_idx']}, chunk idx: {r['chunk_idx']}, score: {r['score']}")
            # `movie_idx` in chunk_metadata is a position in self.documents,
            # not the movie's ID. IDs are not guaranteed to match list indices.
            movie = self.documents[r]
            final_results.append({
                    "id": movie["id"],
                    "title": movie["title"],
                    "description": movie["description"][:100],
                    "score": round(score, 3),
                })
        return final_results[:limit]
    def save_cache(self):
        """Saves embeddings and metadata to disk."""
        # Ensure the cache directory exists
        os.makedirs(os.path.dirname(self.embeddings_path), exist_ok=True)
        
        # FIX: Changed self.embeddings to self.chunk_embeddings to match __init__
        np.save(self.embeddings_path, self.chunk_embeddings)
        
        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(self.chunk_metadata, f, indent=4, ensure_ascii=False)

    def load_cache(self):
        """Loads embeddings and metadata from disk."""
        if not os.path.exists(self.embeddings_path) or not os.path.exists(self.metadata_path):
            print("Cache not found. You need to generate and save it first.")
            return False

        # FIX: Changed self.chunk_embeddings to match __init__
        self.chunk_embeddings = np.load(self.embeddings_path, allow_pickle=True)
        
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            self.chunk_metadata = json.load(f)
            
        return True


def embed_chunks_command():
    # Load the movie documents.
    # Initialize a ChunkedSemanticSearch instance.
    # Load or build the chunk embeddings.
    # Print info about the embeddings in this format:
    documents=loud_data(DATA_PATH)
    semanticSearch=ChunkedSemanticSearch()
    embeddings=semanticSearch.load_or_create_chunk_embeddings(documents)
    print(f"we have  {len(documents)} documents")
    print(f"Generated {len(embeddings)} chunked embeddings")
    print(f"Generated {len(semanticSearch.chunk_metadata)} metadata entries")
    print(f"{semanticSearch.chunk_metadata[0]}")


def semantic_search_command(query:str, limit:int=10):
    documents=loud_data(DATA_PATH)
    semantic_search=ChunkedSemanticSearch()
    semantic_search.load_or_create_chunk_embeddings(documents)
    results=semantic_search.search_chunks(query, limit=limit)
    for i,r in enumerate(results):
        TITLE = r['title']
        SCORE = r['score']
        DOCUMENT = r['description']
        ID = r['id']
        print(f"\n{i+1}. {TITLE} (score: {SCORE:.4f}) Id: {ID}")
        print(f"   {DOCUMENT}...")

