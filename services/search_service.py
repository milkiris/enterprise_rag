from api.models.schemas import EmbeddedChunk
from retrieval.hybrid_search import hybrid_search


class SearchService:
    def __init__(self, embedding_service, reranker):
        self.embedding_service = embedding_service
        self.reranker = reranker

    def search(self, query, chunks:list[EmbeddedChunk], top_k):
        query_embedded = self.embedding_service.embed(query)
        
        candidates = hybrid_search(query, query_embedded, chunks, top_k=20)
        
        results = self.reranker.rerank(query, candidates, top_k=top_k)
        
        return results