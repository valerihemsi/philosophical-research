import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv(override=True)  # .env her zaman shell export'larını ezer

app = FastAPI(
    title="Math Research Platform",
    description="3 agentlı felsefi araştırma platformu",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from routers.research import router as research_router
from routers.chat import router as chat_router
app.include_router(research_router)
app.include_router(chat_router)


@app.get("/health")
async def health():
    return {"status": "ok"}
