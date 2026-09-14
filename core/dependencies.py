from services.search_service import SearchService
from services.chat_service import ChatService
from services.ingest_service import IngestService

from generation.llm import LLMService
from generation.rag_chain import RAGChain
from retrieval.embedding import EmbeddingService
from retrieval.reranker import Reranker
from retrieval.milvus_repository import MilvusRepository
# from storage.document_store import DocumentStore
from retrieval.bm25_search import BM25Index
from core.config import settings

from tools.registry import ToolRegistry
from agent.runtime import AgentRuntime
from tools.knowledge import SearchKnowledgeBaseTool, ListDocumentsTool, GetDocumentMetadataTool

# document_store = DocumentStore()
embedding_service = EmbeddingService()
reranker_service = Reranker()

bm25 = BM25Index()
repository = MilvusRepository(uri=settings.milvus_uri)
ingest_service = IngestService(repository, embedding_service)
search_service = SearchService(embedding_service, reranker_service, repository, bm25)
llm_service = LLMService()

# 你现在内存检索阶段，还需要解决 chunks 从哪里来
chunks = []
rag_chain = RAGChain(search_service=search_service, llm_service=llm_service)
chat_service = ChatService(rag_chain=rag_chain)

# agent 
search_knowledge_tool = SearchKnowledgeBaseTool(search_service=search_service)

list_documents_tool = ListDocumentsTool(document_repository=repository)

get_document_metadata_tool = GetDocumentMetadataTool(document_repository=repository)

tool_registry = ToolRegistry([search_knowledge_tool, list_documents_tool, get_document_metadata_tool])

agent_runtime = AgentRuntime(llm_service=llm_service, tool_registry=tool_registry, max_iteration=5)