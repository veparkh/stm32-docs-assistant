# ─────────────────────────────────────────────────────────────
# STM32 Docs Assistant — backend (FastAPI + Whisper + RAG)
# ─────────────────────────────────────────────────────────────

FROM python:3.11-slim

# Системные зависимости для faster-whisper (ffmpeg для конвертации форматов, libsndfile для аудио)
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Сначала зависимости (отдельным слоем, чтобы кэш срабатывал при изменении только кода)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Затем код приложения
COPY app.py indexer.py ./

# Папки для данных и моделей — заполняются через volumes из compose
RUN mkdir -p /app/pdfs /app/data /root/.cache/huggingface

EXPOSE 8000

# Один воркер: Whisper и Chroma хранят state в памяти, multi-worker сломает
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]