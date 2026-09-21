from fastapi import FastAPI

from api.routes import chat, search, ingest, agent

app = FastAPI(
    title="Enterprise Agent API",
    version="0.1.0",
)


app.include_router(
    agent.router,
    prefix="/agent",
    tags=["agent"],
)

app.include_router(
    search.router,
    prefix="/search",
    tags=["Search"],
)

app.include_router(
    chat.router,
    prefix="/chat",
    tags=["Chat"],
)

app.include_router(
    ingest.router,
    prefix="/ingest",
    tags=["Ingest"],
)