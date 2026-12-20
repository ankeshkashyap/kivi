from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import settings
from routers.auth import router as auth_router
from routers.workspaces import router as workspaces_router
from routers.documents import router as documents_router
from routers.search import router as search_router
from routers.chat import router as chat_router
from routers.datasets import router as datasets_router

app = FastAPI(title="Kivi API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(workspaces_router)
app.include_router(documents_router)
app.include_router(search_router)
app.include_router(chat_router)
app.include_router(datasets_router)

@app.get("/health")
async def health_check():
    return {"status": "ok", "message": "Kivi backend is running!"}