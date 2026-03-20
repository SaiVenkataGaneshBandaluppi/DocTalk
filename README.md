# DocTalk

![DocTalk Logo](assets/logo.svg)

AI-powered document Q&A — upload a PDF and ask questions about its contents in plain language.

[Demo GIF here]

---

## What it does

Upload any PDF document. DocTalk extracts the text, splits it into searchable chunks, and holds them in memory for your session. Ask questions in a chat interface — the system finds the most relevant passages and sends them to an AI model, which answers based only on what is in the document. Each answer shows the source page numbers it was drawn from.

---

## Features

- PDF upload with drag-and-drop support
- Automatic text extraction and chunking with page tracking
- TF-IDF relevance scoring to find the most relevant document passages
- Answers grounded in document content only — no hallucination of outside facts
- Source page tags on every AI response
- Groq cloud inference (fast) with automatic fallback to local Ollama
- Session-based memory — no files written to disk
- Rate limiting and full HTTP security headers on every endpoint
- Clean single-page interface, no frameworks, no CDN dependencies

---

## Tech stack

| Layer | Technology |
|---|---|
| Backend | Python 3.11+, FastAPI, uvicorn |
| PDF processing | PyMuPDF (fitz) |
| Relevance scoring | scikit-learn TF-IDF + cosine similarity |
| Primary AI | Groq API — llama-3.1-8b-instant |
| Fallback AI | Ollama local — llama3.1:8b-instruct-q4_K_M |
| Rate limiting | slowapi |
| Frontend | Single HTML file, embedded CSS and JS |

---

## Prerequisites

- Python 3.11 or higher
- A Groq API key (free at console.groq.com) — **or** Ollama running locally
- If using Ollama: pull the model first

```bash
ollama pull llama3.1:8b-instruct-q4_K_M
```

---

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/SaiVenkataGaneshBandaluppi/DocTalk.git
cd DocTalk

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your Groq API key
cp .env.example .env
# Edit .env and paste your GROQ_API_KEY value

# 5. Start the server
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open your browser at `http://localhost:8000`.

---

## Usage

1. **Upload a PDF** — drag a file onto the upload zone or click to browse. Files up to 10 MB are accepted.
2. **Wait for processing** — the spinner indicates the document is being parsed and indexed.
3. **Ask questions** — type any question about the document and press Enter or click Send.
4. **Read the answer** — each response shows the page numbers the answer came from and which AI model was used.
5. **Remove the document** — click "Remove document" to clear the session and start fresh.

### Example questions

- "What is the main argument of this document?"
- "What methodology was used in the study?"
- "Summarise the conclusions on page 12."
- "What are the key risks identified?"

---

## AI provider notes

**Groq** (default when `GROQ_API_KEY` is set): cloud inference, fast responses, generous free tier.

**Ollama** (automatic fallback): runs entirely on your machine. Requires Ollama installed and the model pulled. No API key needed. Slower on CPU but fully private.

To force Ollama only, leave `GROQ_API_KEY` blank in `.env`.

---

## Hardware requirements

Runs comfortably on 8 GB RAM. No GPU required. Ollama inference on an 8B quantised model fits within typical mid-range hardware.

---

## License

MIT License — Copyright (c) 2026 Sai Venkata Ganesh Bandaluppi. See [LICENSE](LICENSE) for full text.
