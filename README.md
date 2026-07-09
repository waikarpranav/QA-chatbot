# 📄 PDF Q&A Assistant

> Upload a PDF and ask questions in plain English.  
> Every answer is grounded **strictly** in the document's text, with **page-number citations**.  
> If the answer isn't in the PDF, the assistant says so clearly — no hallucinations.

---

## Quick Start

### 1. Prerequisites

- **Node.js** v18 or later
- A **free Google Gemini API key** — get one at https://aistudio.google.com/app/apikey  
  *(No billing required — the free tier is generous for personal use)*

### 2. Install & configure

```bash
npm install

# Create your .env file from the template
copy .env.example .env     # Windows
# cp .env.example .env     # macOS / Linux

# Edit .env and paste your key:
#   GEMINI_API_KEY=AIza...
```

### 3. Run

```bash
npm start
```

Open **http://localhost:3000** in your browser.

---

## Free tier limits (Gemini 2.0 Flash Lite)

| Limit | Amount |
|---|---|
| Requests per minute | 30 RPM |
| Requests per day | 1,500 RPD |
| Tokens per minute | 1,000,000 TPM |
| Cost | **$0** |

For personal or classroom use these limits are more than sufficient.

---

## Features

| Feature | Detail |
|---|---|
| Drag-and-drop upload | Drop a PDF anywhere on the upload panel |
| Multi-document tabs | Each PDF becomes its own workspace in the sidebar |
| Page-level citations | Every AI answer cites specific page numbers |
| "Not found" detection | Clear message when the answer isn't in the document |
| Scanned PDF warning | Detects image-only PDFs and shows an actionable warning |
| In-memory state | No database — all data lives in the Node.js process |
| Multiple PDFs | Upload several PDFs and switch between them freely |

---

## How the Retrieval–Answering Pipeline Works

```
PDF upload
   │
   ▼
[pdf-parse]  Extract text per page
   │
   ▼
[Chunker]  Split into ~400-word chunks with 80-word overlap
           Each chunk is tagged with its source page number(s)
   │
   ▼
[TF-IDF Indexer]  Build a sparse TF-IDF vector for every chunk
                  Stored in memory keyed by document UUID
   │
   ▼
User asks a question
   │
   ▼
[Retriever]  Vectorise the question with the same IDF table
             Compute cosine similarity against all chunk vectors
             Return top-5 most relevant chunks (with page tags)
   │
   ▼
[Gemini 2.0 Flash Lite]  Receives system prompt + context block + question
                         System prompt: answer only from excerpts, cite pages,
                                        say "not found" if absent
   │
   ▼
Answer displayed in chat  +  clickable page-citation badges
```

### Chunking

Text is split into overlapping windows to avoid cutting off answers at chunk
boundaries. With `CHUNK_WORDS = 400` and `CHUNK_OVERLAP = 80`, consecutive
chunks share 80 words, so a passage spanning a boundary still appears intact
in at least one chunk.

### TF-IDF Retrieval

We use a **smoothed IDF** formula:

```
IDF(term) = log( (N+1) / (df(term)+1) ) + 1
```

where `N` is the total number of chunks and `df(term)` is how many chunks
contain the term. Term frequency is normalised by chunk length. At query
time the question is tokenised with the same stop-word list and IDF table,
then scored against every chunk using **cosine similarity**.

---

## API Reference

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/upload` | Upload a PDF (multipart/form-data, field `pdf`) |
| `GET`  | `/api/docs` | List all loaded documents |
| `POST` | `/api/ask` | Ask a question (`{ docId, question }`) |
| `DELETE` | `/api/docs/:id` | Remove a document from memory |

---

## Project Structure

```
project/
├── server.js          # Express server — upload, ask, list, delete routes
├── retrieval.js       # TF-IDF index builder + cosine-similarity query engine
├── public/
│   ├── index.html     # Single-page frontend
│   ├── style.css      # Dark glassmorphism design system
│   └── app.js         # Frontend logic (upload, chat, sidebar)
├── .env.example       # API key template
├── package.json
└── README.md
```

---

## Limitations & future ideas

- **Image-only PDFs**: `pdf-parse` cannot extract text from scanned images.
  The app detects this (< 50 words extracted) and shows a warning.  
  → Future: integrate Tesseract.js for client-side OCR.

- **Very large PDFs**: chunking and indexing happen synchronously.  
  → Future: stream processing with a worker thread.

- **Session persistence**: all state is lost on server restart.  
  → Future: serialise the index to SQLite or a JSON file.

- **Better retrieval**: swap TF-IDF for dense embeddings (e.g. `@xenova/transformers`
  running locally in Node) for improved semantic matching.
