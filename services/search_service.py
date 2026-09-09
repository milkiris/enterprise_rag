# # services/search_services.py
from retrieval.hybrid_search import hybrid_search
# from storage.document_store import DocumentStore

class SearchService:
    def __init__(self, embedding_service, reranker, repository, bm25_index):
        self.embedding_service = embedding_service
        self.reranker = reranker
        self.repository = repository
        self.bm25_index = bm25_index
    
    async def search(self, query, top_k, mode="hybrid_rerank"):
        results = []
        query_embedded = self.embedding_service.embed(query)
        
        dense_results = await self.repository.dense_search(query_embedded, top_k)
        sparse_results = self.bm25_index.bm25_search(query, top_k)
        fused_results = hybrid_search(dense_results, sparse_results, top_k)
        
        if mode == "dense":
            return dense_results
        
        if mode == "bm25":
            return sparse_results
                
        if mode == "hybrid_rerank":
            results = self.reranker.rerank(query, fused_results, top_k=top_k)
            return results
        
        if mode == "hybrid":
            return fused_results

        raise ValueError(f"Unknown search mode: {mode}")
