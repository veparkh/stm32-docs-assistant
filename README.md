# stm32-docs-assistant

Grounded STM32 reference-manual Q&A from Telegram.

This is a Telegram bot that answers STM32 documentation questions by retrieving relevant pages from indexed PDF manuals and sending only that context to Claude. The goal is to avoid hallucinated register names, bit fields, reset values, and configuration steps.

> Status: working MVP for local/demo use. Currently tested mainly with RM0440 / STM32G4 documentation.

## Features

- Telegram interface for STM32 documentation questions
- Grounded answers with manual page references
- Text questions in any language
- Voice-message support via local `faster-whisper`
- PDF upload and asynchronous indexing
- Voyage AI embeddings and reranking
- Persistent ChromaDB vector store
- Docker Compose setup for local/demo deployment
- Telegram user whitelist to control API usage

## How it works

The system is split into two parts:

- **n8n** handles Telegram routing, message type detection, and conversation flow.
- **FastAPI backend** handles retrieval, PDF indexing, vector storage, reranking, and local voice transcription.

```text
User → Telegram → ngrok → n8n (orchestration) → FastAPI backend
                              │                       │
                              │                       ├── Voyage AI       (embeddings + reranker)
                              │                       ├── ChromaDB        (persistent vector store)
                              │                       ├── faster-whisper  (local STT)
                              │                       └── Anthropic Claude (reasoning)
                              │
                              ├── text     → /search → Claude → reply with page references
                              ├── voice    → /transcribe → /search → Claude → reply
                              ├── PDF      → /index async → notify when indexing is done
                              ├── command  → /sources, /delete, /help
                              └── other    → unsupported format response
```

Everything runs in Docker Compose.

## Tech stack

| Layer | Choice |
|---|---|
| Bot transport | Telegram + ngrok HTTPS tunnel |
| Orchestration | n8n self-hosted |
| Backend | Python 3.11, FastAPI, Pydantic |
| Vector store | ChromaDB, persistent on disk |
| Embeddings | Voyage AI `voyage-3-lite` |
| Reranker | Voyage AI `rerank-2.5-lite` |
| STT | `faster-whisper`, medium model, int8 on CPU |
| LLM | Anthropic Claude via n8n Basic LLM Chain |
| Deployment | Docker Compose |


## Design notes

The bot uses a two-stage retrieval pipeline: `voyage-3-lite` first retrieves the top candidate chunks by vector similarity, then `rerank-2.5-lite` reranks them by query-document relevance. This makes a visible difference on broad engineering questions where chapter headings, register tables, and actual configuration procedures can look similar in vector search.

PDF indexing is idempotent. Each file is hashed with SHA-256, so re-running the indexer skips unchanged files, handles renamed PDFs without re-embedding, and preserves indexed chunks if a source file is temporarily missing.

PDF uploads are indexed asynchronously. The backend returns immediately, runs indexing in the background, and notifies the user in Telegram when the document is ready. This avoids Telegram webhook timeouts on large manuals.

Voice messages are transcribed locally with `faster-whisper` inside the backend container. This is slower than cloud STT on CPU, but keeps audio processing inside the deployed system and removes one external dependency.

The current version is intentionally single-tenant: one bot, one shared knowledge base, one operator. A Telegram user-ID whitelist is used to prevent accidental public usage and unexpected API costs.

## Quick start

This setup is intended for local and demo use. It uses ngrok for Telegram webhooks and is not hardened for public deployment.

You will need:

- Docker and Docker Compose
- An [ngrok](https://ngrok.com) account
- An Anthropic API key
- A Voyage AI API key
- A Telegram bot token from [@BotFather](https://t.me/BotFather)

### 1. Create a Telegram bot

Open [@BotFather](https://t.me/BotFather) in Telegram, send `/newbot`, follow the prompts to choose a name and username for your bot, and copy the API token it gives you. You will paste this token into `TELEGRAM_BOT_TOKEN` in the next step.

### 2. Configure environment

```bash
git clone https://github.com/veparkh/stm32-docs-assistant.git
cd stm32-docs-assistant

# Backend secrets
cp backend/.env.example backend/.env
# fill in ANTHROPIC_API_KEY, VOYAGE_API_KEY, TELEGRAM_BOT_TOKEN

# Compose-level config
cp .env.example .env
# fill in:
#   N8N_TELEGRAM_WHITELIST = your numeric Telegram user_id
#   NGROK_WEBHOOK_URL      = your ngrok HTTPS URL
```

You can get your numeric Telegram user ID from `@userinfobot`.

### 3. Start ngrok

In a separate terminal:

```bash
ngrok http 5678
```

Copy the `https://...ngrok-free.dev` URL into `NGROK_WEBHOOK_URL` in `.env`.

### 4. Start services

```bash
docker compose up -d --build
```

The first build takes a few minutes because it downloads Python dependencies, ffmpeg, and the Whisper model. Later starts are faster because the model is cached in a named volume.

### 5. Index the bundled manual

```bash
docker exec stm32-docs-backend python indexer.py
```

This embeds RM0440 into ChromaDB. It is a one-time step and takes around five minutes on a typical laptop.

### 6. Import the n8n workflow

Open `http://localhost:5678`, go to **Workflows → Import from File**, and select:

```text
n8n/workflows/02-stm32-docs-bot.template.json
```

For each Telegram, Anthropic, and HTTP Header credential, create your own credential and bind it to the affected nodes. The workflow template does not include secrets.

Then activate the workflow.

### 7. Talk to the bot

Send your Telegram bot a question. Try `/help` first.

## Commands

| Command | Description |
|---|---|
| `/help` | Show basic usage |
| `/sources` | List indexed documents |
| `/delete <filename>` | Remove an indexed document |

## Current limitations

- Single-tenant knowledge base
- Intended for local/demo deployment, not public production hosting
- Backend endpoints are not production-authenticated yet
- Fixed-size chunks instead of section-aware parsing


