from retrieval.chunking import chunk_text
from api.models.schemas import EmbeddedChunk
# from retrieval.embedding import EmbeddingService

class IngestService:
    def __init__(self, embedding_service):
        self.embedding_service = embedding_service
        
    def ingest(self, content: str):
        chunks = chunk_text(content)
        
        embedded_chunks = []
        for i, chunk in enumerate(chunks):
            embedding = self.embedding_service.embed(chunk)
            embedded_chunks.append(EmbeddedChunk(chunk_id=i, text=chunk, embedding=embedding))
        
        # print(embedded_chunks[0])
        return embedded_chunks