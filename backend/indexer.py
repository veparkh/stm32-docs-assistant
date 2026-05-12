"""
indexer.py — индексация PDF в ChromaDB для RAG.

Поведение:
    - Хэширует каждый PDF по SHA-256
    - Сравнивает с manifest.json:
        * новый хэш         → индексирует
        * хэш есть, имя то же → пропускает
        * хэш есть, имя другое → обновляет имя в manifest и в chunks
    - PDF, которые есть в manifest, но пропали с диска, помечает present_on_disk=false

Использование как CLI:
    python indexer.py                # обычный режим
    python indexer.py --reindex      # снести всё и проиндексировать с нуля

Использование как модуля (из app.py):
    from indexer import index_one_pdf, IndexResult
    result = index_one_pdf(Path("/path/to/file.pdf"))
"""

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import chromadb
import voyageai
from dotenv import load_dotenv
from pypdf import PdfReader


# ---------------------- Конфигурация ----------------------

BASE_DIR = Path(__file__).parent
PDFS_DIR = BASE_DIR / "pdfs"
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = DATA_DIR / "chroma"
MANIFEST_PATH = DATA_DIR / "manifest.json"

COLLECTION_NAME = "stm32_docs"
EMBEDDING_MODEL = "voyage-3-lite"
EMBEDDING_DIM = 512

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
EMBED_BATCH_SIZE = 64
CHROMA_ADD_BATCH = 4000


# ---------------------- Результат индексации одного PDF ----------------------

IndexStatus = Literal["indexed", "skipped", "renamed", "empty", "failed"]


@dataclass
class IndexResult:
    status: IndexStatus
    filename: str
    file_hash: str
    chunks_added: int = 0
    old_filename: str | None = None    # для renamed
    error: str | None = None           # для failed


# ---------------------- Утилиты ----------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"indexed": []}


def save_manifest(manifest: dict) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)


def find_record_by_hash(manifest: dict, file_hash: str) -> dict | None:
    for rec in manifest["indexed"]:
        if rec["hash"] == file_hash:
            return rec
    return None


# ---------------------- Чтение и нарезка PDF ----------------------

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = text.strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def extract_chunks_from_pdf(pdf_path: Path) -> list[dict]:
    reader = PdfReader(str(pdf_path))
    result = []
    for page_idx, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            continue
        for chunk in chunk_text(text):
            result.append({"text": chunk, "page": page_idx})
    return result


# ---------------------- Эмбеддинги ----------------------

def embed_chunks(voyage_client: voyageai.Client, texts: list[str]) -> list[list[float]]:
    all_embeddings = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        resp = voyage_client.embed(batch, model=EMBEDDING_MODEL, input_type="document")
        all_embeddings.extend(resp.embeddings)
    return all_embeddings


# ---------------------- Внутренние операции с Chroma ----------------------

def _store_chunks(collection, file_hash: str, filename: str, chunks: list[dict], embeddings: list[list[float]]) -> int:
    ids = [f"{file_hash}_{i}" for i in range(len(chunks))]
    texts = [c["text"] for c in chunks]
    metadatas = [
        {"source": filename, "page": c["page"], "content_hash": file_hash}
        for c in chunks
    ]
    total = len(ids)
    for i in range(0, total, CHROMA_ADD_BATCH):
        end = min(i + CHROMA_ADD_BATCH, total)
        collection.add(
            ids=ids[i:end],
            documents=texts[i:end],
            embeddings=embeddings[i:end],
            metadatas=metadatas[i:end],
        )
    return total


def _rename_in_chroma(collection, file_hash: str, new_name: str) -> int:
    existing = collection.get(where={"content_hash": file_hash})
    ids = existing["ids"]
    metadatas = existing["metadatas"]
    if not ids:
        return 0
    new_metadatas = [{**md, "source": new_name} for md in metadatas]
    collection.update(ids=ids, metadatas=new_metadatas)
    return len(ids)


# ---------------------- Главная функция: индексация одного PDF ----------------------

def index_one_pdf(pdf_path: Path, voyage_client=None, chroma_client=None, collection=None) -> IndexResult:
    """
    Индексирует один PDF. Можно вызывать из CLI и из app.py.
    
    Если voyage_client/chroma_client/collection не переданы — создаст временные.
    Если переданы (как из app.py с переиспользуемыми клиентами из state) — использует их.
    """
    if not pdf_path.exists():
        return IndexResult(status="failed", filename=pdf_path.name, file_hash="", error="file not found")
    if pdf_path.suffix.lower() != ".pdf":
        return IndexResult(status="failed", filename=pdf_path.name, file_hash="", error="not a PDF")

    # Клиенты — переиспользуем переданные или создаём
    if voyage_client is None:
        voyage_client = voyageai.Client()
    if collection is None:
        if chroma_client is None:
            chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        collection = chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    file_hash = sha256_file(pdf_path)
    file_size = pdf_path.stat().st_size

    manifest = load_manifest()
    existing = find_record_by_hash(manifest, file_hash)

    # Уже в индексе под тем же именем
    if existing is not None and existing["original_filename"] == pdf_path.name:
        existing["present_on_disk"] = True
        save_manifest(manifest)
        return IndexResult(
            status="skipped",
            filename=pdf_path.name,
            file_hash=file_hash,
            chunks_added=existing["chunks_count"],
        )

    # Уже в индексе под другим именем — переименовываем
    if existing is not None and existing["original_filename"] != pdf_path.name:
        old_name = existing["original_filename"]
        updated = _rename_in_chroma(collection, file_hash, pdf_path.name)
        existing["original_filename"] = pdf_path.name
        existing["present_on_disk"] = True
        save_manifest(manifest)
        return IndexResult(
            status="renamed",
            filename=pdf_path.name,
            file_hash=file_hash,
            chunks_added=updated,
            old_filename=old_name,
        )

    # Новый файл — индексируем
    try:
        chunks = extract_chunks_from_pdf(pdf_path)
    except Exception as e:
        return IndexResult(status="failed", filename=pdf_path.name, file_hash=file_hash, error=f"PDF parse: {e}")

    if not chunks:
        return IndexResult(status="empty", filename=pdf_path.name, file_hash=file_hash)

    try:
        texts = [c["text"] for c in chunks]
        embeddings = embed_chunks(voyage_client, texts)
    except Exception as e:
        return IndexResult(status="failed", filename=pdf_path.name, file_hash=file_hash, error=f"embed: {e}")

    try:
        added = _store_chunks(collection, file_hash, pdf_path.name, chunks, embeddings)
    except Exception as e:
        return IndexResult(status="failed", filename=pdf_path.name, file_hash=file_hash, error=f"chroma: {e}")

    manifest["indexed"].append({
        "hash": file_hash,
        "original_filename": pdf_path.name,
        "size_bytes": file_size,
        "indexed_at": now_iso(),
        "chunks_count": added,
        "present_on_disk": True,
    })
    save_manifest(manifest)

    return IndexResult(status="indexed", filename=pdf_path.name, file_hash=file_hash, chunks_added=added)


# ---------------------- CLI ----------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Index PDFs into ChromaDB for RAG.")
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Wipe existing index and manifest, then index everything from scratch",
    )
    args = parser.parse_args()

    load_dotenv()
    if not os.getenv("VOYAGE_API_KEY"):
        sys.exit("ERROR: VOYAGE_API_KEY is not set. Check your .env file.")

    PDFS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if args.reindex:
        print("--reindex: wiping existing index and manifest")
        if MANIFEST_PATH.exists():
            MANIFEST_PATH.unlink()
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

    # Создаём клиентов один раз — переиспользуем для всех PDF
    voyage_client = voyageai.Client()
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    pdf_files = sorted(PDFS_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in {PDFS_DIR}. Add files and re-run.")
        return

    stats = {"indexed": 0, "skipped": 0, "renamed": 0, "empty": 0, "failed": 0}
    disk_hashes: set[str] = set()

    for pdf_path in pdf_files:
        print(f"\n[{pdf_path.name}]")
        result = index_one_pdf(pdf_path, voyage_client, chroma_client, collection)
        disk_hashes.add(result.file_hash)
        stats[result.status] += 1

        if result.status == "indexed":
            print(f"  ✓ indexed {result.chunks_added} chunks")
        elif result.status == "skipped":
            print(f"  = already indexed ({result.chunks_added} chunks), skip")
        elif result.status == "renamed":
            print(f"  ~ renamed: {result.old_filename} → {result.filename} ({result.chunks_added} chunks)")
        elif result.status == "empty":
            print(f"  ! no extractable text")
        elif result.status == "failed":
            print(f"  ✗ failed: {result.error}")

    # Пометить отсутствующие на диске
    manifest = load_manifest()
    for rec in manifest["indexed"]:
        was_present = rec.get("present_on_disk", True)
        is_present = rec["hash"] in disk_hashes
        rec["present_on_disk"] = is_present
        if was_present and not is_present:
            print(f"\n[!] {rec['original_filename']} no longer on disk (index preserved)")
    save_manifest(manifest)

    print(
        f"\nDone. Indexed: {stats['indexed']}, "
        f"skipped: {stats['skipped']}, renamed: {stats['renamed']}, "
        f"empty: {stats['empty']}, failed: {stats['failed']}"
    )


if __name__ == "__main__":
    main()