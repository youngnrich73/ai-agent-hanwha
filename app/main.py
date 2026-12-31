# app/main.py
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from app.agent.service import close_checkpointer
from app.routers import ask, chat, memos, agent

Path("data").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("data/ai_agent.log", encoding="utf-8"),
    ],
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        yield
    finally:
        await close_checkpointer()


app = FastAPI(title="사내 규정 도우미 API", version="0.6.0", lifespan=lifespan)
app.include_router(chat.router)
app.include_router(memos.router)
app.include_router(ask.router)
app.include_router(agent.router)


@app.get("/health")
def health():
    return {"status": "ok"}
