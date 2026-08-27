from pydantic import BaseModel

class ChatRequest(BaseModel):
    message: str

class SearchRequest(BaseModel):
    query: str
    
    
class IngestRequest(BaseModel):
    content: str
    
    
class EmbeddedChunk(BaseModel):
    chunk_id: int
    text: str
    embedding: list[float]

class SearchResult(BaseModel):
    chunk_id: int
    text: str
    score: float
    
    
class RAGResponse(BaseModel):
    answer: str
    sources: list[SearchResult]