"""
app.py — FastAPI-сервис для RAG-поиска и индексации PDF.

Two-stage retrieval:
    1. bi-encoder  (voyage-3-lite)     → vector search, top OVERSAMPLE_K candidates
    2. cross-encoder (rerank-2.5-lite) → semantic re-ranking, top req.top_k

Эндпоинты:
    GET  /health      — проверка живости
    POST /search      — найти top_k релевантных фрагментов
    POST /index       — асинхронно проиндексировать новый PDF
    GET  /sources     — список проиндексированных документов

Запуск (из папки backend):
    uvicorn app:app --reload --port 8000

Docs: http://localhost:8000/docs
"""

import asyncio
import json
import os
import shutil
import tempfile 
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import chromadb
import httpx
import voyageai
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from faster_whisper import WhisperModel

from indexer import (
    PDFS_DIR,
    COLLECTION_NAME,
    CHROMA_DIR,
    MANIFEST_PATH,
    index_one_pdf,
)


# ---------------------- Конфигурация ----------------------

EMBEDDING_MODEL = "voyage-3-lite"
RERANK_MODEL = "rerank-2.5-lite"
OVERSAMPLE_K = 20

TELEGRAM_API_BASE = "https://api.telegram.org"

WHISPER_MODEL_SIZE = "medium"
WHISPER_DEVICE = "cpu"            
WHISPER_COMPUTE_TYPE = "int8"     



state: dict = {}


# ---------------------- Pydantic-модели ----------------------

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=20)


class SearchHit(BaseModel):
    text: str
    source: str
    page: int
    distance: float
    rerank_score: float


class SearchResponse(BaseModel):
    query: str
    hits: list[SearchHit]


class SourceInfo(BaseModel):
    filename: str
    chunks_count: int
    indexed_at: str
    present_on_disk: bool


class IndexResponse(BaseModel):
    job_id: str
    status: str
    filename: str
    message: str

class TranscribeResponse(BaseModel):
    text: str
    language: str
    duration: float

# ---------------------- Lifespan ----------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()
    if not os.getenv("VOYAGE_API_KEY"):
        raise RuntimeError("VOYAGE_API_KEY is not set. Check your .env file.")

    state["voyage"] = voyageai.Client()
    state["chroma"] = chromadb.PersistentClient(path=str(CHROMA_DIR))
    state["collection"] = state["chroma"].get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    state["telegram_token"] = os.getenv("TELEGRAM_BOT_TOKEN", "")


    print(f"[startup] loading Whisper model '{WHISPER_MODEL_SIZE}' on {WHISPER_DEVICE}...")
    state["whisper"] = WhisperModel(
        WHISPER_MODEL_SIZE,
        device=WHISPER_DEVICE,
        compute_type=WHISPER_COMPUTE_TYPE,
    )
    print(f"[startup] Whisper ready")
    
    print(f"[startup] collection ready: {state['collection'].count()} chunks indexed")
    yield


app = FastAPI(
    title="STM32 Docs Assistant — Retrieval Backend",
    description="RAG-сервис: two-stage retrieval + async PDF indexing.",
    version="0.3.0",
    lifespan=lifespan,
)


# ---------------------- Telegram notification helper ----------------------

async def _send_telegram_message(chat_id: int, text: str) -> None:
    """Отправляет сообщение в Telegram. Тихо логирует ошибку, не падает."""
    token = state.get("telegram_token")
    if not token:
        print(f"[telegram] no token, skipping message to {chat_id}: {text[:80]}")
        return
    url = f"{TELEGRAM_API_BASE}/bot{token}/sendMessage"
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            await client.post(url, json={
                "chat_id": chat_id,
                "text": text,
                "parse_mode": "Markdown",
            })
    except Exception as e:
        print(f"[telegram] send failed: {e}")


# ---------------------- Эндпоинты ----------------------

@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "collection": COLLECTION_NAME,
        "chunks_indexed": state["collection"].count(),
        "embedding_model": EMBEDDING_MODEL,
        "rerank_model": RERANK_MODEL,
    }


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    try:
        q_emb = state["voyage"].embed(
            [req.query],
            model=EMBEDDING_MODEL,
            input_type="query",
        ).embeddings[0]
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Voyage embed failed: {e}")

    try:
        result = state["collection"].query(
            query_embeddings=[q_emb],
            n_results=OVERSAMPLE_K,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chroma query failed: {e}")

    documents = result["documents"][0]
    metadatas = result["metadatas"][0]
    distances = result["distances"][0]

    if not documents:
        return SearchResponse(query=req.query, hits=[])

    try:
        rerank_response = state["voyage"].rerank(
            query=req.query,
            documents=documents,
            model=RERANK_MODEL,
            top_k=req.top_k,
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Voyage rerank failed: {e}")

    hits = [
        SearchHit(
            text=documents[item.index],
            source=metadatas[item.index]["source"],
            page=metadatas[item.index]["page"],
            distance=distances[item.index],
            rerank_score=item.relevance_score,
        )
        for item in rerank_response.results
    ]
    return SearchResponse(query=req.query, hits=hits)


@app.post("/index", response_model=IndexResponse, status_code=202)
async def index_pdf(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="PDF file to index"),
    notify_chat_id: int | None = Form(None, description="Telegram chat ID to notify when done"),
    original_filename: str | None = Form(None, description="Optional override for filename"),
) -> IndexResponse:
    """
    Принимает PDF, сохраняет в pdfs/, запускает индексацию в фоне.
    Сразу возвращает 202 Accepted с job_id. По окончании пишет в Telegram (если задан chat_id).
    """
    PDFS_DIR.mkdir(parents=True, exist_ok=True)

    # Если клиент передал original_filename (как n8n с file_name из Telegram),
    # используем его; иначе — то, что в multipart-поле.
    final_name = original_filename or file.filename or "uploaded.pdf"
    # Защита от path traversal: только базовое имя файла
    final_name = Path(final_name).name

    if not final_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are accepted")

    dest_path = PDFS_DIR / final_name

    try:
        with open(dest_path, "wb") as out:
            shutil.copyfileobj(file.file, out)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {e}")
    finally:
        await file.close()

    job_id = str(uuid.uuid4())[:8]
    background_tasks.add_task(_run_indexing_and_notify, dest_path, notify_chat_id, job_id)

    return IndexResponse(
        job_id=job_id,
        status="accepted",
        filename=final_name,
        message="File received. Indexing in background. You'll get a notification when done.",
    )


async def _run_indexing_and_notify(pdf_path: Path, chat_id: int | None, job_id: str) -> None:
    """
    Фоновая задача: индексирует PDF и отправляет результат в Telegram.
    index_one_pdf синхронная и долгая — выгоняем в thread executor,
    чтобы не блокировать FastAPI's event loop.
    """
    print(f"[index job {job_id}] starting indexing of {pdf_path.name}")

    loop = asyncio.get_running_loop()
    try:
        result = await loop.run_in_executor(
            None,  # default thread pool
            lambda: index_one_pdf(
                pdf_path,
                voyage_client=state["voyage"],
                chroma_client=state["chroma"],
                collection=state["collection"],
            ),
        )
    except Exception as e:
        print(f"[index job {job_id}] FAILED with exception: {e}")
        if chat_id:
            await _send_telegram_message(chat_id, f"❌ Indexing failed: {e}")
        return

    print(f"[index job {job_id}] result: {result.status} ({result.chunks_added} chunks)")

    if chat_id is None:
        return

    # Формируем красивое сообщение по статусу
    if result.status == "indexed":
        msg = (
            f"✅ *{result.filename}* indexed.\n"
            f"Added {result.chunks_added} chunks to the knowledge base.\n"
            f"You can now ask questions about it."
        )
    elif result.status == "skipped":
        msg = (
            f"ℹ️ *{result.filename}* is already indexed "
            f"({result.chunks_added} chunks). No action needed."
        )
    elif result.status == "renamed":
        msg = (
            f"♻️ Updated filename in the index: "
            f"*{result.old_filename}* → *{result.filename}* "
            f"({result.chunks_added} chunks)."
        )
    elif result.status == "empty":
        msg = f"⚠️ *{result.filename}*: no extractable text. Is this a scanned PDF?"
    else:  # failed
        msg = f"❌ Indexing *{result.filename}* failed: {result.error}"

    await _send_telegram_message(chat_id, msg)


@app.get("/sources", response_model=list[SourceInfo])
def sources() -> list[SourceInfo]:
    if not MANIFEST_PATH.exists():
        return []
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    return [
        SourceInfo(
            filename=rec["original_filename"],
            chunks_count=rec["chunks_count"],
            indexed_at=rec["indexed_at"],
            present_on_disk=rec.get("present_on_disk", True),
        )
        for rec in manifest.get("indexed", [])
    ]

@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe(
    file: UploadFile = File(..., description="Audio file (ogg, mp3, wav, m4a)"),
) -> TranscribeResponse:
    """
    Speech-to-text через локальный faster-whisper.
    Принимает аудиофайл, возвращает текст и определённый язык.
    """

    suffix = Path(file.filename or "audio.oga").suffix or ".oga"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        try:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name
        finally:
            await file.close()

    try:
        loop = asyncio.get_running_loop()
        segments_gen, info = await loop.run_in_executor(
            None,
            lambda: state["whisper"].transcribe(tmp_path, beam_size=5),
        )
        # Generator → строка
        text = " ".join(seg.text.strip() for seg in segments_gen).strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Whisper transcribe failed: {e}")
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    return TranscribeResponse(
        text=text,
        language=info.language,
        duration=info.duration,
    )

@app.delete("/sources/{filename}")
def delete_source(filename: str) -> dict:
    """
    Удаляет все chunks документа из Chroma и запись из manifest.
    Файл с диска НЕ удаляется (на случай если нужно переиндексировать).
    """
    # Защита от path traversal
    safe_name = Path(filename).name
    if safe_name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    if not MANIFEST_PATH.exists():
        raise HTTPException(status_code=404, detail="No manifest found")

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    # Находим запись по имени
    target = None
    for rec in manifest.get("indexed", []):
        if rec["original_filename"] == safe_name:
            target = rec
            break

    if target is None:
        raise HTTPException(status_code=404, detail=f"'{safe_name}' not in index")

    file_hash = target["hash"]
    chunks_count = target["chunks_count"]

    # Удаляем chunks из Chroma по content_hash
    try:
        state["collection"].delete(where={"content_hash": file_hash})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chroma delete failed: {e}")

    # Удаляем запись из manifest
    manifest["indexed"] = [r for r in manifest["indexed"] if r["hash"] != file_hash]
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    return {
        "status": "deleted",
        "filename": safe_name,
        "chunks_removed": chunks_count,
    }
