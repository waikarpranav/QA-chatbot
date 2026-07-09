# Q&A Chatbot (Marginalia) — ML System Design & Production Evolution

This document outlines the architectural blueprints, trade-offs, and failure points of scaling our current Q&A Chatbot (in-memory document store + local sparse TF-IDF) into a production-grade enterprise RAG (Retrieval-Augmented Generation) system handling 100,000+ documents and thousands of concurrent users.

---

## 1. High-Level Scalability Bottlenecks: What Breaks First?

Our current implementation uses:
1. **In-Memory Store (`docStore`)**: Documents and TF-IDF indexes live entirely in NodeJS RAM.
2. **Sparse Retrieval (`retrieval.js`)**: Calculates cosine similarity on-the-fly across all document chunks.
3. **Synchronous Ingestion**: Extraction, chunking, and index building happen inside the HTTP request loop (`/api/upload`).
4. **Direct API calls**: Calls Gemini directly without rate-limit buffering or query caching.

### What breaks under load:
* **RAM Exhaustion**: Uploading 1,000 PDFs (each 20MB) will trigger an Out-Of-Memory (OOM) crash in Node.
* **CPU Bottleneck**: Calculating cosine similarity on-the-fly for millions of sparse vectors blocks Node's single-threaded event loop, freezing the app for other users.
* **HTTP Timeouts**: Extracting text from a large document synchronously causes the upload request to hang and timeout.
* **Rate Limits (429s)**: Concurrent users will instantly exhaust Gemini's free tier quotas.

---

## 2. Ingestion Pipeline & Retrieval at Scale

```mermaid
graph TD
    User[User Uploads PDF] --> Gateway[API Gateway / Express]
    Gateway --> S3[Object Store - AWS S3 / MinIO]
    Gateway --> Queue[Message Queue - RabbitMQ / Redis]
    
    Queue --> Worker1[Async Worker 1 - Text Extraction]
    Queue --> Worker2[Async Worker 2 - Text Extraction]
    
    Worker1 --> Chunker[Semantic Chunker]
    Chunker --> Embed[Embedding Service - TEI / OpenAI API]
    Embed --> VectorDB[(Vector DB - pgvector / Milvus / Qdrant)]
```

### Ingestion Pipeline
To process **10,000+ PDFs**, we must isolate ingestion from the serving layer using an asynchronous event-driven pipeline:

1. **Object Storage**: Files are uploaded directly to an object store (like AWS S3 or MinIO) using pre-signed URLs. The server only handles metadata.
2. **Task Queue**: The upload triggers an event placed in a message queue (Redis/Celery or RabbitMQ).
3. **Worker Pool**: Decoupled background workers pick up files from the queue, extract text using high-throughput libraries (like PyMuPDF/fitz), chunk the text, generate embeddings, and write them to the Vector Database.

### Chunking Strategy & Retrieval Swap
Our current code split chunks simply by a fixed word-count limit (`CHUNK_WORDS = 250`). In production, this can break sentences in half, ruining semantics.

* **Upgrade**: Switch to **Semantic Chunking**. Split text into sentences using regex/NLTK, then merge sentences based on cosine-similarity distance between adjacent sentence embeddings. This ensures each chunk represents a single, complete topic.
* **Retrieval Swap (TF-IDF vs. Dense Embeddings)**:

| Metric | Sparse Retrieval (TF-IDF / BM25) | Dense Retrieval (Vector Embeddings) |
|---|---|---|
| **Mechanism** | Exact keyword matching, frequency-based scoring. | Semantic similarity in dense vector space (e.g. 1536 dimensions). |
| **Strengths** | Fast, zero-cost, no model required, matches exact codes/SKUs/proper nouns perfectly. | Catches synonyms, conceptual matches, and semantic meaning regardless of exact vocabulary. |
| **Weaknesses** | Fails completely on synonyms (e.g., searches "automobile" but document says "car"). | High resource usage (GPU), subscription costs, poor at matching specific product IDs or codes. |
| **Scale Limit** | High CPU overhead when searching millions of vectors sequentially. | $O(\log N)$ search speed using HNSW (Hierarchical Navigable Small World) index graphs. |

#### Hybrid Search Recommendation:
In production, use **Hybrid Search**: Combine dense retrieval (using vectors) with sparse retrieval (using BM25/TF-IDF) via **Reciprocal Rank Fusion (RRF)**, and run the top 20 candidates through a **Cross-Encoder Re-ranker** model (like Cohere Rerank or BGE-Reranker). This gives the best of both worlds (semantic matching + keyword precision).

---

## 3. Storage Layer Architecture: SQLite vs. pgvector vs. Dedicated Stores

As index files grow, they can no longer sit in RAM. We must choose a persistent storage solution:

```
                  ┌────────────────────────────────────────────────┐
                  │              Vector Database Options           │
                  └───────────────────────┬────────────────────────┘
                                          │
         ┌────────────────────────────────┼────────────────────────────────┐
         ▼                                ▼                                ▼
  [ Relational + Vector ]          [ Dedicated Store ]             [ InMemory / Search ]
     Postgres + pgvector             Qdrant / Milvus                    FAISS / HNSWLib
  - Pros: Single DB, ACID           - Pros: Super fast,              - Pros: Light, fast,
    compliance, join data             dynamic metadata filters         easy local testing.
  - Cons: Slower scaling            - Cons: Another database         - Cons: No persistence,
    on extreme writes.                to maintain, high cost.          no metadata management.
```

### Comparison & Selection
1. **PostgreSQL + pgvector** (Recommended):
   * **Why**: It keeps all relational data (User accounts, document metadata, chat histories) and vector embeddings in a single database. This allows atomic updates—deleting a document deletes its metadata and vector embeddings in a single SQL transaction.
2. **Dedicated stores (Qdrant, Milvus, Pinecone)**:
   * **Why**: Select this only if document count exceeds 50 million. They index vectors on GPU and support high-throughput indexing, but introduce architectural overhead.

---

## 4. Serving Layer: Concurrent Users, Caching, and Fallbacks

Gemini Studio free tier limits us to **15 RPM (Requests Per Minute)**. If 20 users ask a question simultaneously, the system crashes with a 429 status code.

```mermaid
sequenceDiagram
    participant User
    participant Server as serving_layer.js
    participant Cache as Redis Cache
    participant Queue as Request Rate Limiter (Token Bucket)
    participant LLM as Google Gemini API
    participant LocalLLM as Ollama (Local Fallback)

    User->>Server: POST /api/ask (Question)
    Server->>Cache: Check if Query+Doc hash exists
    alt Cache Hit
        Cache-->>Server: Return Cached Answer
        Server-->>User: Display Cached Answer
    else Cache Miss
        Server->>Queue: Request token to call API
        alt Token Available
            Queue-->>Server: Token Granted
            Server->>LLM: Call Gemini API
            alt API Success (200 OK)
                LLM-->>Server: Return Generated Answer
                Server->>Cache: Save Answer in Redis (TTL: 24h)
                Server-->>User: Display Answer
            else API Rate Limit (429) or Down
                Server->>LocalLLM: Route to Local LLM (Ollama - Llama 3)
                LocalLLM-->>Server: Return Offline Generated Answer
                Server-->>User: Display Answer (with offline tag)
            end
        else Token Rate Limited
            Server-->>User: Show custom warning ("Queue busy, waiting...")
        end
    end
```

### Serving Guardrails
* **Redis Cache**: Hash the query along with the active document ID. If a user asks the exact same question (or highly similar according to semantic cache thresholds), return the cached answer instantly without hitting Gemini.
* **Token Bucket Rate Limiter**: Use Redis to implement a token bucket rate limiter. If requests exceed 15 RPM, queue the incoming requests and yield them slowly.
* **Ollama Offline Fallback**: If Gemini fails with a 429 error or a network exception, the server catches the error and redirects the prompt to a locally running **Ollama** instance (configured with a lightweight model like `llama3`). The response is returned to the user with a subtle indicator badge: *"Offline Mode active (Ollama fallback)"*.

---

## 5. Evaluation: How Do We Know Retrieval Quality is High?

In classical ML, we evaluate models using static test datasets. In RAG, since both the documents and queries are highly dynamic, we need an automated evaluation framework.

We measure performance using **RAG Triad Metrics** via tools like **Ragas** or **TruLens**:

```
                          ┌──────────────────────┐
                          │       Question       │
                          └──────┬────────┬──────┘
                                 │        │
                   Query         │        │  Answer
                   Relevance     │        │  Relevance
                                 ▼        ▼
                      ┌────────────┐    ┌──────────┐
                      │  Context   ├────►  Answer  │
                      └────────────┘    └──────────┘
                                 Groundedness
```

### 1. Context Relevance (Precision & Recall)
* **What it measures**: Did we retrieve the *correct* chunks for the query, and did we retrieve *only* relevant chunks?
* **Metric**: **Recall@K** (Is the answer-containing chunk inside our top-K results?) and **Mean Reciprocal Rank (MRR)** (How high up in the list is the most relevant chunk?).

### 2. Groundedness (Faithfulness)
* **What it measures**: Does the generated answer contain information *not* found in the retrieved context? (Checking for hallucinations).
* **Metric**: Evaluated by using a stronger LLM (e.g. GPT-4o) as an evaluator. It extracts facts from the generated answer and checks if each fact is present in the context.

### 3. Answer Relevance
* **What it measures**: Did the AI actually answer the user's question, or did it dodge it?
* **Metric**: Semantic similarity between the generated answer and the original question.
