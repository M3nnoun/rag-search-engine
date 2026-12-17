from lib.search_utils import loud_data,DATA_PATH,loud_stop_words,STOP_WORDS_PATH
import string
from nltk.stem import PorterStemmer
from typing import List
import pickle
from collections import defaultdict,Counter
from dataclasses import dataclass,field
import math
BM25_K1 = 1.5
BM25_B = 0.75


@dataclass
class InvertedIndex:
    index:dict =field(default_factory=lambda :defaultdict(set))# token:ids
    docmap:dict =field(default_factory=dict)#id:tokes
    term_frequencies: dict = field(default_factory=lambda: defaultdict(Counter))
    doc_lengths:dict=field(default_factory=dict)
    # index file is in this path C:\Users\Abdelfatah MENNOUN\Documents\learn\rag-search-engine\cashe
    index_path:str="cashe/index.pkl"
    
    # def __init__(self):
    #     self.index: dict = {}  # token -> list of doc ids
    #     self.docmap: dict = {} # doc id -> list of tokens

    def __add_document(self, doc_id, text):
        tokens=tokenize_text(text)
        for token in set(tokens):
            self.index[token].add(doc_id)
        self.term_frequencies[doc_id].update(tokens)
        ##update documents lengths
        self.doc_lengths[doc_id]=len(tokens)

    def get_documents(self, term):
        return sorted(list(self.index.get(term)))
    def build(self):
        movies=loud_data(DATA_PATH)
        for movie in movies:
            movie_id=movie['id']
            text=f"{movie['title']} {movie['description']}"
            tilte_tokens=tokenize_text(text)
            self.docmap[movie_id]=  tilte_tokens
            self.__add_document(movie_id,text)

    def save(self):
        with open(self.index_path,"wb") as file:
            pickle.dump(self.index,file)
            file.close()
        with open("cashe/docmap.pkl","wb") as file:
            pickle.dump(self.docmap,file)
            file.close()
        with open("cashe/term_frequencies.pkl","wb") as file:
            pickle.dump(self.term_frequencies,file)
            file.close()
        with open("cashe/doc_lengths.pkl","wb") as file:
            pickle.dump(self.doc_lengths,file)
            file.close()

    def load(self):
        with open("cashe/index.pkl","rb") as file:
            self.index=pickle.load(file)
            file.close()
        with open("cashe/docmap.pkl","rb") as file:
            self.docmap=pickle.load(file)
            file.close()
        with open("cashe/term_frequencies.pkl","rb") as file:
            self.term_frequencies=pickle.load(file)
            file.close()
        with open("cashe/doc_lengths.pkl","rb") as file:
            self.doc_lengths=pickle.load(file)
            file.close()

    def get_tf(self, doc_id, term):
        tokens = tokenize_text(term)
        if len(tokens) != 1:
            raise ValueError("Can only query 1 token at a time")
        
        # 1. Extract the actual string from the list!
        actual_token = tokens[0] 
        
        # 2. Look up the string in the Counter
        return self.term_frequencies[doc_id][actual_token]
    
    def get_idf(self,term):
        term=tokenize_text(term)[0]
        total_docs=list(self.term_frequencies.keys())
        total_docs_count=len(total_docs)
        term_match_doc_count=0
        for id in total_docs:
            term_match_doc_count+=1 if self.get_tf(id,term)>0 else 0
        return math.log((total_docs_count + 1) / (term_match_doc_count + 1))

    def get_tf_idf(self,doc_id,term):
        return self.get_idf(term)* self.get_tf(doc_id,term)
    
    # def get_bm25_idf(self, term: str) -> float:
    #     term=tokenize_text(term)[0]
    #     total_docs=list(self.term_frequencies.keys())
    #     total_docs_count=len(total_docs)
    #     term_match_doc_count=0
    #     for id in total_docs:
    #         term_match_doc_count+=1 if self.get_tf(id,term)>0 else 0
    #     # print("inside BM25")
    #     # print(term_match_doc_count)
    #     # print(len(self.index[term]))
    #     # print("outside BM25")
    #     ##log((N - df + 0.5) / (df + 0.5) + 1)
    #     return math.log((total_docs_count-term_match_doc_count+0.5)/(term_match_doc_count+0.5)+1)
    def get_bm25_idf(self, term: str) -> float:
        tokens = tokenize_text(term)
        if not tokens:
            return 0.0

        term = tokens[0]
        total_docs_count = len(self.term_frequencies)
        term_match_doc_count = len(self.index.get(term, ()))

        return math.log(
            (total_docs_count - term_match_doc_count + 0.5)
            / (term_match_doc_count + 0.5)
            + 1
        )

    def get_bm25_tf(self, doc_id, term, k1=BM25_K1,b=BM25_B):
        term=tokenize_text(term)[0]
        #tf_component = (tf * (k1 + 1)) / (tf + k1)
        # Length normalization factor
        #length_norm = 1 - b + b * (doc_length / avg_doc_length)
        length_norm = 1 - b + b * (self.doc_lengths[doc_id] / self.__get_avg_doc_length())
        tf=self.get_tf(doc_id,term)
        #tf_component = (tf * (k1 + 1)) / (tf + k1 * length_norm)
        return (tf * (k1 + 1)) / (tf + k1 * length_norm)

    def __get_avg_doc_length(self) -> float:
        number_docs=len(self.doc_lengths.keys())
        total_tokens=sum([doc[1] for doc in self.doc_lengths.items()])
        return total_tokens/number_docs

    def bm25(self, doc_id, term):
        # Check if term exists in the index first
        if term not in self.index:
            return 0
        return self.get_bm25_tf(doc_id, term) * self.get_bm25_idf(term)

    def bm25_search(self, query, limit):
        query_tokens = tokenize_text(query)

        if not query_tokens:
            return []

        # Load titles from the movie data, keyed by movie ID
        movies = loud_data(DATA_PATH)
        titles_by_id = {
            movie["id"]: (movie["title"], movie["description"])
            for movie in movies
        }

        candidate_doc_ids = set()
        for token in query_tokens:
            if token in self.index:
                candidate_doc_ids.update(self.index[token])

        dictionary_score = {}
        for doc_id in candidate_doc_ids:
            score = 0
            for token in query_tokens:
                score += self.bm25(doc_id, token)

            if score > 0:
                dictionary_score[doc_id] = score

        sorted_scores = sorted(
            dictionary_score.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        return [
            {
                "doc_id": doc_id,
                "title": titles_by_id.get(doc_id, "Unknown title")[0],
                "score": score,
                "description": titles_by_id.get(doc_id, "Unknown description")[1],
            }
            for doc_id, score in sorted_scores[:limit]
        ]

def build_command():
    index_obj=InvertedIndex()
    index_obj.build()
    index_obj.save()
    docs=index_obj.get_documents("merida")
    print(docs)
    print(f"First document for token 'merida' = {docs[0]}")

def get_tf_command(doc_id,term):
    index_obj=InvertedIndex()
    index_obj.load()
    return index_obj.get_tf(doc_id,term)

def get_idf_command(term):
    index_obj=InvertedIndex()
    index_obj.load()
    return index_obj.get_idf(term)

def get_tf_idf_command(doc_id,term):
    index_obj=InvertedIndex()
    index_obj.load()
    return index_obj.get_tf_idf(doc_id,term)

def bm25_tf_command(doc_id,term,k1,b):
    index_obj=InvertedIndex()
    index_obj.load()
    return index_obj.get_bm25_tf(doc_id,term,k1,b)

def bm25_idf_command(term):
    index_obj=InvertedIndex()
    index_obj.load()
    return index_obj.get_bm25_idf(term)
def search_command(query,limit):
    index_obj=InvertedIndex()
    index_obj.load()
    return index_obj.bm25_search(query,limit)


def clean_text(text):
    clean_text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return clean_text

def tokenize_text(text:str):
    stop_words=loud_stop_words(STOP_WORDS_PATH)
    stemmer = PorterStemmer()
    text=clean_text(text)
    tokenes=text.split()
    return [stemmer.stem(token) for token in tokenes if token not in stop_words]

def has_matching_token(query_tokens,movie_tokens):
    for q in query_tokens:
        for mt in movie_tokens:
            if q in mt:
                return True
    return False


def find_movies(query:str,n_results=5):
    # movies=loud_data(DATA_PATH)
    index_obj=InvertedIndex()
    index_obj.load()
    q_tokenes=tokenize_text(query)
    movies_results=[]
    seen,r=set(),[]
    for token in q_tokenes:
        matching_docs_ids=index_obj.get_documents(token)
        for matching_docs_id in matching_docs_ids:
            if matching_docs_id in seen:
                continue
            matching_doc=index_obj.docmap[matching_docs_id]
            r.append(matching_doc)
            if len(r)>= n_results:
                return r
    return r