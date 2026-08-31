from api.models.schemas import EmbeddedChunk
from retrieval.hybrid_search import hybrid_search
from retrieval.bm25_search import bm25_search
from retrieval.vector_search import similarity_search_topK

from observability.metrics import Timer

# from storage.document_store import DocumentStore

class SearchService:
    def __init__(self, embedding_service, reranker, document_store):
        self.embedding_service = embedding_service
        self.reranker = reranker
        self.document_store = document_store

    async def search(self, query, top_k, mode="hybrid_rerank"):
        chunks = self.document_store.get_all()
        
        results = []
        
        if mode == "hybrid_rerank":
            query_embedded = self.embedding_service.embed(query)
            candidates = hybrid_search(query, query_embedded, chunks, top_k=20)
            results = self.reranker.rerank(query, candidates, top_k=top_k)
            
        if mode == "bm25":
            return bm25_search(query, chunks, top_k)
        
        if mode == "hybrid":
            query_embedded = self.embedding_service.embed(query)
            return hybrid_search(query, query_embedded, chunks, top_k=top_k)
        
        if mode == "dense":
            query_embedded = self.embedding_service.embed(query)
            return similarity_search_topK(query_embedded, chunks,top_k=2)
            
        return results