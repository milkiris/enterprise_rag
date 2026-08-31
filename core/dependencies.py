from services.search_service import SearchService
from services.chat_service import ChatService
from services.ingest_service import IngestService

from generation.llm import LLMService
from generation.rag_chain import RAGChain
from retrieval.embedding import EmbeddingService
from retrieval.reranker import Reranker
from storage.document_store import DocumentStore

document_store = DocumentStore()
embedding_service = EmbeddingService()
reranker_service = Reranker()

ingest_service = IngestService(embedding_service=embedding_service)

search_service = SearchService(embedding_service, reranker_service, document_store)
llm_service = LLMService()

# 你现在内存检索阶段，还需要解决 chunks 从哪里来
chunks = []

rag_chain = RAGChain(search_service=search_service, llm_service=llm_service,document_store=document_store)

chat_service = ChatService(rag_chain=rag_chain)