from fastapi import APIRouter
from api.models.schemas import ChatRequest
from core.dependencies import chat_service
from observability.metrics import Timer
import uuid
# from uuid import UUID

router = APIRouter()

@router.post("/chat")

async def chat(request: ChatRequest):
    return await chat_service.chat(request.message)