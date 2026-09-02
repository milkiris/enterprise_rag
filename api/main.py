from contextlib import asynccontextmanager
from fastapi import FastAPI

from core.dependencies import repository, bm25
from api.models.schemas import Chunk

app = FastAPI()

@asynccontextmanager
async def lifespan(app: FastAPI):
    rows = repository.list_chunks()
    chunks = [
        Chunk(
            chunk_id=row["chunk_id"],
            document_id=row["document_id"],
            filename=row["filename"],
            page=row["page"],
            text=row["text"],
        )
        for row in rows
    ]

    bm25.build(chunks)
    yield

app = FastAPI(lifespan=lifespan)