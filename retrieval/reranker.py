from api.models.schemas import SearchResult
from FlagEmbedding import FlagReranker

class Reranker:
    def __init__(self):
        self.model = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=True)
        
    def rerank(self, query, documents:list[SearchResult], top_k):
        pairs = [(query, doc.text) for doc in documents]
        
        scores = self.model.compute_score(pairs, normalize=True)
        
        reranker_result = []
        for document, score in zip(documents, scores):
            reranker_result.append(SearchResult(chunk_id=document.chunk_id, document_id=document.document_id,text=document.text, score=float(score), filename=document.filename, page=document.page))
        
        reranker_result.sort(key=lambda result: result.score, reverse=True)
        
        return reranker_result[:top_k]