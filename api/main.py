from fastapi import FastAPI
from api.routes import chat, search, ingest

app = FastAPI()

@app.get("/health")
async def health():
    return {
        "status": "ok"
    }


app.include_router(chat.router)
app.include_router(search.router)
app.include_router(ingest.router)