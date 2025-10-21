from fastapi import FastAPI
from .routers import metadata, keyframes, rag, search, scores

app = FastAPI(title="Project Insights V1_2 API", version="0.1.0")

app.include_router(metadata.router, prefix="/metadata", tags=["metadata"])
app.include_router(keyframes.router, prefix="/keyframes", tags=["keyframes"])
app.include_router(rag.router, prefix="/rag", tags=["rag"])
app.include_router(search.router, prefix="/search", tags=["search"])
app.include_router(scores.router, prefix="/analytics", tags=["analytics"])

@app.get("/health")
async def health():
    return {"status": "ok"}
