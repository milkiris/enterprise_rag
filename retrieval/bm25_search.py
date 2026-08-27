from rank_bm25 import BM25Okapi
import re
from api.models.schemas import SearchResult, EmbeddedChunk

def tokenize(text):
    return re.findall(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*", text.lower())

def bm25_search(query, chunks:list[EmbeddedChunk], top_k):
    tokenized_corpus = [tokenize(chunk.text) for chunk in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    tokenized_query = tokenize(query)
    
    doc_scores = bm25.get_scores(tokenized_query)
    top_indices = doc_scores.argsort()[::-1][:top_k]
    
    result = []
    for index in top_indices:
        if doc_scores[index] <= 0:
            continue
        
        chunk = chunks[index]
        result.append(SearchResult(chunk_id=chunk.chunk_id, text=chunk.text, score= doc_scores[index]))
        
    return result
    
    