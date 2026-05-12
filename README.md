# stm32-docs-assistant

A Telegram bot for asking STM32 reference-manual questions without digging through a 2,000-page PDF manually.

It retrieves the relevant manual pages, sends only those excerpts to Claude, and replies with an answer that cites specific pages. Accepts text questions, voice messages, and PDF uploads.

## Why I built it

I work with STM32 microcontrollers daily — HRTIM, FreeRTOS, motor control. Finding the right register and bit field in a 2,000-page reference manual is a recurring tax on the work. Asking an LLM directly is faster but unreliable: model memory confidently produces wrong formulas and made-up bit positions, and on embedded a wrong bit field means hours on the oscilloscope.

This project is the practical fix I wanted for myself. A bot that grounds every answer in the actual manual, and refuses to answer when retrieval doesn't find a confident source instead of making something up.

It also became a way to put together the AI engineering stack I've been moving toward: retrieval, reranking, async indexing, multi-provider orchestration. The embedded background is the reason it exists; the AI stack is what makes it work.

## What it does

You ask a question in any language. The bot searches indexed STM32 documentation (currently RM0440, around 7,100 chunks), feeds the top-relevant pages to Claude, and replies with a focused engineering answer.

Example:

> **You:** How do I configure SPI data size on STM32G4?
>
> **Bot:** In `SPI_CR2`, set `DS[3:0]` (bits 11:8) to one less than the desired frame size — `0111` for 8-bit, `1111` for 16-bit. The default value `0111` corresponds to 8-bit frames. (RM0440, p. 1838)

If the retrieved excerpts don't contain a clear answer, the bot says so instead of inventing one.

You can send the bot text, a voice message, or a PDF. Voice messages are transcribed locally with faster-whisper before going through the same retrieval pipeline. PDF uploads are indexed asynchronously — the bot acknowledges immediately and pings you when indexing is done. The bot also understands a few commands: `/sources` lists indexed documents, `/delete <filename>` removes one, `/help` shows usage.

## Architecture

The system is intentionally split into two parts. n8n owns Telegram routing and conversation flow, and the Python backend owns the heavy work — retrieval, indexing, and transcription.

```
User → Telegram → ngrok → n8n (orchestration) → FastAPI backend
                              │                       │
                              │                       ├── Voyage AI  (embeddings + reranker)
                              │                       ├── ChromaDB   (persistent vector store)
                              │                       ├── faster-whisper (local STT)
                              │                       └── Anthropic Claude (reasoning)
                              │
                              ├── text     → /search → Claude → reply with citations
                              ├── voice    → /transcribe → /search → Claude → reply
                              ├── PDF      → /index (async, notifies when done)
                              ├── command  → /sources, /delete, /help
                              └── other    → polite "format not supported"
```

Everything runs in Docker Compose.

## Tech stack

| Layer | Choice |
|---|---|
| Bot transport | Telegram + ngrok (HTTPS tunnel for webhooks) |
| Orchestration | n8n self-hosted |
| Backend | Python 3.11, FastAPI, Pydantic |
| Vector store | ChromaDB (persistent, on disk) |
| Embeddings | Voyage AI `voyage-3-lite` |
| Reranker | Voyage AI `rerank-2.5-lite` |
| STT | `faster-whisper` (medium model, int8 on CPU) |
| LLM | Anthropic Claude (via n8n's Basic LLM Chain) |
| Deployment | Docker Compose |

## Key design decisions

### Two-stage retrieval

A single bi-encoder is fast but imprecise. On broad queries like "how to configure SPI", a bi-encoder often ranks the table of contents above the actual procedure — both look similar to the query, but only one contains the answer.

The backend does two passes. First, the bi-encoder `voyage-3-lite` returns the top 20 candidates by cosine similarity. This is fast because document embeddings are pre-computed at index time. Then the cross-encoder `rerank-2.5-lite` reranks those 20 by joint query-document scoring and returns the top 5. The cross-encoder is slower but reads the pair together, so it can tell that a procedural section actually answers a "how to" query while a table of contents only points to the answer.

The difference is measurable. Before reranking, "how to configure SPI" returned mostly chapter headings and the bot refused to answer for lack of useful context. After reranking, the top result is page 1838 with the actual register procedure: `SPI_CR2`, `DS[3:0]`, `SSOE`, `FRXTH`, DMA setup.

### Idempotent indexing

Every PDF is hashed with SHA-256, and the indexer checks the manifest before doing work. If the hash is new, it embeds the file and stores it. If the hash exists with the same filename, it skips. If the hash exists under a different filename, it renames the entries in Chroma metadata and the manifest without re-embedding. If a file in the manifest disappears from disk, it gets flagged `present_on_disk: false` but the chunks are preserved.

The result is that `python indexer.py` is safe to re-run, supports rename without re-embedding, and won't silently lose state when files disappear.

### Async PDF indexing with self-notification

`POST /index` returns `202 Accepted` immediately and runs indexing as a `BackgroundTask`. When indexing finishes, the backend itself sends the completion notification to the user via the Telegram Bot API.

This sidesteps Telegram's webhook timeout (~30 seconds) on PDFs that take minutes to embed. n8n stays responsive, the user gets a quick "Got it, indexing..." and a "Done" message later.

### Local Whisper instead of cloud STT

Voice transcription runs inside the backend container via `faster-whisper`. No external STT API, no user audio leaving the local network. The trade-off is 5–7 seconds latency per short voice message on CPU vs sub-second on cloud Whisper — acceptable for a chat bot, and it removes one cloud dependency from the stack.

### Single-tenant by design

One shared knowledge base, one bot. Per-user isolation is in *Future work*. The bot includes a Telegram user-ID whitelist (configured via env var) so a public discovery of the bot's username doesn't burn the operator's API credits.

## Quick start

This setup is intended for local and demo use. It uses ngrok for Telegram webhooks and is not hardened for public deployment — see *Future work* below.

You'll need Docker and Docker Compose, an [ngrok](https://ngrok.com) account (free tier is enough), API keys from [Anthropic](https://console.anthropic.com) and [Voyage AI](https://dash.voyageai.com), and a Telegram bot token from [@BotFather](https://t.me/BotFather).

### 1. Configure environment

```bash
git clone https://github.com/veparkh/stm32-docs-assistant.git
cd stm32-docs-assistant

# Backend secrets
cp backend/.env.example backend/.env
# fill in ANTHROPIC_API_KEY, VOYAGE_API_KEY, TELEGRAM_BOT_TOKEN

# Compose-level config
cp .env.example .env
# fill in:
#   N8N_TELEGRAM_WHITELIST = your numeric Telegram user_id (get it from @userinfobot)
#   NGROK_WEBHOOK_URL      = your ngrok HTTPS URL (next step)
```

### 2. Start ngrok

In a separate terminal:

```bash
ngrok http 5678
```

Copy the `https://...ngrok-free.dev` URL into `NGROK_WEBHOOK_URL` in `.env`.

### 3. Start services

```bash
docker compose up -d --build
```

The first build takes a few minutes — downloading Python dependencies, ffmpeg, and the Whisper model. Subsequent starts are fast because the model is cached in a named volume.

### 4. Index the bundled manual

```bash
docker exec stm32-docs-backend python indexer.py
```

This embeds RM0440 into ChromaDB. One-time, around 5 minutes.

### 5. Import the n8n workflow

Open `http://localhost:5678`, go to Workflows → Import from File, and select `n8n/workflows/02-stm32-docs-bot.template.json`. For each Telegram, Anthropic, and HTTP Header credential, create your own and bind it to the affected nodes — the template ships without secrets. Then activate the workflow.

### 6. Talk to the bot

Send your bot a question on Telegram. Try `/help` first.

## Examples

Planned, to be added with real transcripts after the next round of testing: Claude answering an HRTIM deadtime question without RAG versus a grounded answer from RM0440, an SPI configuration query before and after adding the cross-encoder reranker, and text and voice Telegram queries with page citations.

## Future work

Things deliberately not implemented in the MVP:

- **Evals.** A held-out set of ~20 STM32 questions with known ground-truth pages, scored by recall@5. `OVERSAMPLE_K=20` is currently a heuristic; with evals it becomes a measured choice.
- **Multi-tenancy.** Each Telegram user should have an isolated collection, via `tenant_id` in Chroma metadata plus a filter at query time. The current single-tenant model is fine for a personal bot; not fine for public deployment.
- **Authentication on `/index`.** Right now anyone with network access to the backend can upload a PDF. The whitelist on the n8n side covers the Telegram entry point, but the FastAPI side needs API-key middleware before this leaves `localhost`.
- **Rate limiting** per Telegram user-id with `aiolimiter`, to control Voyage and Anthropic API spend.
- **Section-aware chunking.** Fixed-size 800-character chunks are simple but lose document structure. Splitting on RM section boundaries would improve retrieval precision.
- **Streaming responses.** Claude streams tokens; currently the bot waits for the full reply, then sends one message. With Telegram `editMessageText`, the user could see the answer typing live.

## Project structure

```
.
├── backend/
│   ├── app.py              # FastAPI: /search, /index, /transcribe, /sources, /health
│   ├── indexer.py          # idempotent PDF → Chroma indexer, also reusable from app.py
│   ├── requirements.txt
│   ├── Dockerfile
│   ├── .env.example        # ANTHROPIC_API_KEY, VOYAGE_API_KEY, TELEGRAM_BOT_TOKEN
│   └── pdfs/
│       └── rm0440.pdf      # bundled for the demo
├── n8n/
│   └── workflows/
│       └── 02-stm32-docs-bot.template.json   # importable workflow, no secrets
├── docker-compose.yml      # n8n + backend, one command to start everything
├── .env.example            # N8N_TELEGRAM_WHITELIST, NGROK_WEBHOOK_URL
└── README.md
```

## License

MIT for project code.

The bundled `rm0440.pdf` is the property of STMicroelectronics, included here for convenience so the demo runs out of the box. For the authoritative and latest version, download it from [st.com](https://www.st.com).

---

Built by [Vitaly Parkhomenko](https://github.com/veparkh).