from fastapi import APIRouter
from api.models.schemas import IngestRequest
# from services.ingest_service import IngestService
from core.dependencies import ingest_service, document_store

router = APIRouter()

@router.post("/ingest")

async def ingest(request: IngestRequest):
    chunks = ingest_service.ingest(request.content)
    document_store.add(chunks)
    
    return {
        "chunks": chunks
    }