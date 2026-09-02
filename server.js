/**
 * server.js
 * ---------
 * Express backend for PDF Q&A Assistant.
 * Uses Google Gemini (gemini-2.5-flash) — free tier from AI Studio.
 *
 * Routes:
 *   POST   /api/upload           — PDF upload, text extraction, index build
 *   POST   /api/ask              — retrieve chunks, call Gemini, return answer
 *   GET    /api/docs             — list loaded documents
 *   DELETE /api/docs/:id         — remove document + history
 *   DELETE /api/docs/:id/history — clear conversation history only
 */

'use strict';

require('dotenv').config();

const path     = require('path');
const express  = require('express');
const multer   = require('multer');
const pdfParse = require('pdf-parse');
const { GoogleGenAI } = require('@google/genai');
const { v4: uuidv4 }  = require('uuid');
const { buildIndex } = require('./retrieval');
const { Pool } = require('pg');
const pool = new Pool({
  connectionString: process.env.DATABASE_URL,
});

async function initDB() {
  try {
    await pool.query(`
      CREATE TABLE IF NOT EXISTS documents (
          id UUID PRIMARY KEY,
          name VARCHAR(255) NOT NULL,
          page_count INTEGER NOT NULL,
          created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
      );

      CREATE TABLE IF NOT EXISTS chunks (
          id SERIAL PRIMARY KEY,
          document_id UUID REFERENCES documents(id) ON DELETE CASCADE,
          chunk_index INTEGER NOT NULL,
          content TEXT NOT NULL,
          pages INTEGER[] NOT NULL 
      );

      CREATE TABLE IF NOT EXISTS terms (
          id SERIAL PRIMARY KEY,
          term VARCHAR(255) UNIQUE NOT NULL,
          document_frequency INTEGER DEFAULT 0 
      );

      CREATE TABLE IF NOT EXISTS chunk_terms (
          chunk_id INTEGER REFERENCES chunks(id) ON DELETE CASCADE,
          term_id INTEGER REFERENCES terms(id) ON DELETE CASCADE,
          term_frequency INTEGER NOT NULL, 
          PRIMARY KEY (chunk_id, term_id)
      );
    `);
    console.log("✅ Database tables verified/created!");
  } catch (err) {
    console.error("❌ Database initialization failed:", err);
  }
}

// ── Config ────────────────────────────────────────────────────────────────────

const PORT    = process.env.PORT || 3000;
const API_KEY = process.env.GEMINI_API_KEY;

// Primary model; fallback tried on 429 / NOT_FOUND
const MODEL_PRIMARY  = 'gemini-2.5-flash';
const MODEL_FALLBACK = 'gemini-2.5-flash-lite';

const CHUNK_WORDS         = 250;  // smaller chunks → more precise retrieval
const CHUNK_OVERLAP       = 50;
const TOP_K               = 8;    // retrieve more candidates
const MAX_HISTORY         = 20;   // max stored turns (user + model messages)
const MIN_WORDS_THRESHOLD = 50;

if (!API_KEY) {
  console.error('\n❌  GEMINI_API_KEY is not set.');
  console.error('    Get a free key at https://aistudio.google.com/app/apikey');
  console.error('    Then add it to .env:  GEMINI_API_KEY=your_key_here\n');
  process.exit(1);
}

// ── Gemini client ─────────────────────────────────────────────────────────────

const genai = new GoogleGenAI({ apiKey: API_KEY });

// ── In-memory document store ──────────────────────────────────────────────────
// docStore[id] = { id, name, pageCount, chunks, index, history }
// history[] = Gemini "contents" format: { role: 'user'|'model', parts:[{text}] }

const docStore = {};

// ── Express setup ─────────────────────────────────────────────────────────────

const app = express();
app.use(express.json());
app.use(express.static(path.join(__dirname, 'public')));

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 50 * 1024 * 1024 },
  fileFilter: (_req, file, cb) => {
    if (file.mimetype === 'application/pdf') cb(null, true);
    else cb(new Error('Only PDF files are accepted.'));
  },
});

// ── Text chunking ─────────────────────────────────────────────────────────────

function buildChunks(pageTexts) {
  // Flatten all words, tracking source page for every word
  const words = [];
  for (const { pageNum, text } of pageTexts) {
    for (const w of text.split(/\s+/).filter(Boolean)) {
      words.push({ w, pageNum });
    }
  }

  const chunks = [];
  let start = 0;
  while (start < words.length) {
    const slice = words.slice(start, start + CHUNK_WORDS);
    const text  = slice.map(x => x.w).join(' ');
    // pages array — the ONLY source of truth for page numbers used in citations
    const pages = [...new Set(slice.map(x => x.pageNum))].sort((a, b) => a - b);
    chunks.push({ text, pages });
    if (start + CHUNK_WORDS >= words.length) break;
    start += CHUNK_WORDS - CHUNK_OVERLAP;
  }
  return chunks;
}

// ── Query expansion (disabled on free tier — halves API call cost) ───────────
// Uncomment the body and set ENABLE_QUERY_EXPANSION=true in .env if you
// have a paid API key with higher rate limits.
const ENABLE_QUERY_EXPANSION = process.env.ENABLE_QUERY_EXPANSION === 'true';

async function expandQuery(question, model) {
  if (!ENABLE_QUERY_EXPANSION) return [];
  try {
    const resp = await genai.models.generateContent({
      model,
      contents: `Generate 2 alternative keyword search phrasings for this question. ` +
                `Return ONLY the phrasings, one per line, no numbering or explanation:\n"${question}"`,
    });
    const text = resp.text || '';
    return text.split('\n').map(s => s.trim()).filter(Boolean).slice(0, 2);
  } catch {
    return [];
  }
}

// ── Multi-phrasing retrieval ──────────────────────────────────────────────────

function retrieveChunks(index, question, alternatives, k) {
  const allPhrasings = [question, ...alternatives];
  const bestByText   = new Map();

  for (const phrasing of allPhrasings) {
    for (const r of query(index, phrasing, k * 2)) {
      const existing = bestByText.get(r.text);
      if (!existing || r.score > existing.score) bestByText.set(r.text, r);
    }
  }

  return [...bestByText.values()]
    .sort((a, b) => b.score - a.score)
    .slice(0, k)
    .filter(r => r.score > 0);
}

// ── System instruction ────────────────────────────────────────────────────────

const SYSTEM_INSTRUCTION =
`You are a knowledgeable research assistant helping users understand a specific document. You have access to excerpts extracted from that document.

GROUNDING RULE (critical): Answer ONLY using information explicitly present in the document excerpts provided in each message. Do not draw on any outside knowledge, general knowledge, or information not found in the excerpts. If the excerpts do not contain enough information to answer, respond clearly with: "The provided excerpts do not contain enough information to answer this question."

When answering:
- Explain concepts clearly in your own words rather than copying text verbatim.
- Use formatting where it aids clarity: short headers (##), bullet points, **bold key terms**.
- After every specific claim, cite the source page using ONLY the page numbers shown in the [Excerpt N — Page(s) X] headers — for example (p. X) or (pp. X, Y). Never cite a number you find inside the body text of an excerpt; use only the header page numbers.
- Match depth to the question: a brief factual question gets a concise answer; "explain in detail" gets a thorough structured response.
- Be precise: if excerpts contain a specific number, definition, formula, or named list, state it exactly as written.
- In multi-turn conversations, refer naturally to what was discussed earlier without re-explaining it.
- If multiple excerpts support the same point, synthesize them rather than listing each separately.

GROUNDING RULE (repeated for emphasis): Use ONLY information from the provided document excerpts. Never answer from general or outside knowledge.`;

// ── Gemini call with retry-on-429 ─────────────────────────────────────────────

async function callGemini(params, retries = 2) {
  // Retry delays match Gemini free-tier rate-limit reset window (~40 seconds)
  const delays = [15000, 40000];
  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      return await genai.models.generateContent(params);
    } catch (err) {
      const errStr = err?.message ?? '';
      const is429  = err?.status === 429 ||
                     errStr.includes('429') ||
                     errStr.includes('RESOURCE_EXHAUSTED') ||
                     errStr.includes('quota');

      if (is429 && attempt < retries) {
        const wait = delays[attempt];
        console.warn(`[Gemini] Rate limit hit. Retrying in ${wait / 1000}s... (attempt ${attempt + 1})`);
        await new Promise(r => setTimeout(r, wait));
        continue;
      }
      throw err;
    }
  }
}

// ── Routes ────────────────────────────────────────────────────────────────────

// POST /api/upload
app.post('/api/upload', upload.single('pdf'), async (req, res) => {
  if (!req.file) return res.status(400).json({ error: 'No file received.' });

  try {
    const data = await pdfParse(req.file.buffer);

    let pageTexts = [];
    let pageCount = 0;

    await pdfParse(req.file.buffer, {
      pagerender(pageData) {
        return pageData.getTextContent().then(tc => {
          pageCount++;
          const text = tc.items.map(i => i.str).join(' ').trim();
          pageTexts.push({ pageNum: pageCount, text });
          return text;
        });
      },
    });

    // Fallback if pagerender never fired
    if (pageTexts.length === 0 && data.text) {
      pageTexts = [{ pageNum: 1, text: data.text }];
    }

    const totalWords = pageTexts.reduce(
      (s, p) => s + p.text.split(/\s+/).filter(Boolean).length, 0
    );

    if (totalWords < MIN_WORDS_THRESHOLD) {
      return res.status(422).json({
        error: 'image_only',
        message:
          'This PDF appears to be scanned or image-only — no readable text was found. ' +
          'Please use a PDF with selectable text, or run it through an OCR tool first.',
      });
    }

    const chunks = buildChunks(pageTexts);
    const { tfs, df } = buildIndex(chunks);
    const id     = uuidv4();
    const name   = req.file.originalname;

    // 1. Insert the Document
    await pool.query(
      `INSERT INTO documents (id, name, page_count) VALUES ($1, $2, $3)`,
      [id, name, pageTexts.length]
    );

    // 2. Insert Terms (Vocabulary)
    const termIdMap = {};
    const termPromises = Object.entries(df).map(async ([term, docFreq]) => {
      const termRes = await pool.query(
        `INSERT INTO terms (term, document_frequency) VALUES ($1, $2)
         ON CONFLICT (term) DO UPDATE SET document_frequency = terms.document_frequency + EXCLUDED.document_frequency
         RETURNING id`,
        [term, docFreq]
      );
      termIdMap[term] = termRes.rows[0].id;
    });
    await Promise.all(termPromises);

    // 3. Insert Chunks & Chunk_Terms
    for (let i = 0; i < chunks.length; i++) {
      const chunk = chunks[i];
      const tf = tfs[i];
      
      const chunkRes = await pool.query(
        `INSERT INTO chunks (document_id, chunk_index, content, pages) VALUES ($1, $2, $3, $4) RETURNING id`,
        [id, i, chunk.text, chunk.pages]
      );
      const chunkId = chunkRes.rows[0].id;
      
      const promises = [];
      for (const [term, freq] of Object.entries(tf)) {
         promises.push(pool.query(
           `INSERT INTO chunk_terms (chunk_id, term_id, term_frequency) VALUES ($1, $2, $3)`,
           [chunkId, termIdMap[term], freq]
         ));
      }
      await Promise.all(promises);
    }

    console.log(`[Upload] "${name}" — ${pageTexts.length} pages, ${chunks.length} chunks (${CHUNK_WORDS}-word chunks)`);

    return res.json({ id, name, pageCount: pageTexts.length, chunkCount: chunks.length, wordCount: totalWords });
  } catch (err) {
    console.error('Upload error:', err);
    return res.status(500).json({ error: 'Failed to parse PDF.', detail: err.message });
  }
});

// POST /api/ask
app.post('/api/ask', async (req, res) => {
  const { docId, question } = req.body;
  if (!docId || !question) {
    return res.status(400).json({ error: 'docId and question are required.' });
  }
  const docRes = await pool.query('SELECT name FROM documents WHERE id = $1', [docId]);
  if (docRes.rows.length === 0) {
    return res.status(404).json({ error: 'Document not found.' });
  }

  const model = docStore[docId]?.activeModel || MODEL_PRIMARY;

  // Step 1: Prepare query tokens
  const alternatives = await expandQuery(question, model);
  const allPhrasings = [question, ...alternatives].join(' ').toLowerCase();
  const qTokens = allPhrasings.replace(/[^a-z0-9\s]/g, ' ').split(/\s+/).filter(t => t.length > 1);

  // Step 2: Run dynamic TF-IDF query in PostgreSQL
  const querySql = `
    SELECT c.pages, c.content as text,
           SUM(ct.term_frequency * (LOG((SELECT COUNT(*) FROM chunks WHERE document_id = $1) / (t.document_frequency + 1.0)) + 1)) as score
    FROM chunks c
    JOIN chunk_terms ct ON c.id = ct.chunk_id
    JOIN terms t ON ct.term_id = t.id
    WHERE c.document_id = $1 AND t.term = ANY($2)
    GROUP BY c.id, c.pages, c.content
    ORDER BY score DESC
    LIMIT $3
  `;
  const resultRes = await pool.query(querySql, [docId, qTokens, TOP_K]);
  const results = resultRes.rows;

  // Keep history working in memory for this tutorial
  if (!docStore[docId]) docStore[docId] = { history: [] }; 
  const doc = docStore[docId];

  // ── Citation verification log ──────────────────────────────────────────────
  console.log(`\n[Retrieval] Query: "${question}" — ${results.length} chunks:`);
  results.forEach((r, i) => {
    console.log(`  [${i}] pages=[${r.pages.join(', ')}]  score=${r.score.toFixed(4)}  "${r.text.slice(0, 70).replace(/\n/g, ' ')}..."`);
  });
  // ──────────────────────────────────────────────────────────────────────────

  if (results.length === 0) {
    return res.json({
      answer: 'The provided excerpts do not contain enough information to answer this question.',
      citations: [],
    });
  }

  // Step 3: Build context block — excerpt headers are the AUTHORITATIVE page source
  const contextBlock = results
    .map((r, i) => `[Excerpt ${i + 1} — Page(s) ${r.pages.join(', ')}]\n${r.text}`)
    .join('\n\n---\n\n');

  const currentUserText =
    `Relevant document excerpts for this question:\n\n${contextBlock}\n\n---\n\nQuestion: ${question}`;

  // Step 4: Build Gemini "contents" array (history + current turn)
  //         Trim to MAX_HISTORY messages to control token growth
  const trimmedHistory = doc.history.slice(-MAX_HISTORY);
  const contents = [
    ...trimmedHistory,
    { role: 'user', parts: [{ text: currentUserText }] },
  ];

  // Step 5: Call Gemini with system instruction, retry on 429
  try {
    const response = await callGemini({
      model,
      config: {
        systemInstruction: SYSTEM_INSTRUCTION,
        temperature:     0.4,
        maxOutputTokens: 2000,
      },
      contents,
    });

    const answer = response.text ?? 'No response from model.';

    // Persist this turn into history (Gemini format: role 'user' / 'model')
    doc.history.push({ role: 'user',  parts: [{ text: currentUserText }] });
    doc.history.push({ role: 'model', parts: [{ text: answer }] });
    if (doc.history.length > MAX_HISTORY) {
      doc.history = doc.history.slice(doc.history.length - MAX_HISTORY);
    }

    // Page numbers come directly from retrieved chunks — single source of truth
    const allPages = [...new Set(results.flatMap(r => r.pages))].sort((a, b) => a - b);

    return res.json({
      answer,
      citations: allPages,
      chunks: results.map(r => ({ pages: r.pages, score: r.score })),
    });

  } catch (err) {
    console.error('Gemini API error:', err);

    const errStr  = err?.message ?? '';
    const is429   = err?.status === 429 || errStr.includes('RESOURCE_EXHAUSTED') || errStr.includes('quota');
    const is404   = err?.status === 404 || errStr.includes('NOT_FOUND') || errStr.includes('not found');

    // Auto-fallback: if primary model not available, switch this doc to fallback
    if (is404 && model === MODEL_PRIMARY) {
      console.warn(`[Gemini] ${MODEL_PRIMARY} not found — switching to ${MODEL_FALLBACK}`);
      doc.activeModel = MODEL_FALLBACK;
      return res.status(503).json({
        error: `Model ${MODEL_PRIMARY} is unavailable for this API key. Retrying with ${MODEL_FALLBACK} — please ask your question again.`,
        isModelFallback: true,
      });
    }

    return res.status(is429 ? 429 : 502).json({
      error: is429
        ? 'Rate limit reached — please wait a moment and try again.'
        : 'Failed to get answer from AI.',
      detail:      errStr,
      isRateLimit: is429,
    });
  }
});

// GET /api/docs
app.get('/api/docs', async (_req, res) => {
  try {
    const docsRes = await pool.query(
      `SELECT d.id, d.name, d.page_count as "pageCount", COUNT(c.id)::int as "chunkCount"
       FROM documents d
       LEFT JOIN chunks c ON d.id = c.document_id
       GROUP BY d.id, d.name, d.page_count`
    );
    res.json(docsRes.rows.map(d => ({
      ...d,
      model: docStore[d.id]?.activeModel || MODEL_PRIMARY
    })));
  } catch (err) {
    console.error('Failed to fetch documents:', err);
    res.status(500).json({ error: 'Failed to fetch documents.' });
  }
});

// DELETE /api/docs/:id/history  — clear only conversation history
app.delete('/api/docs/:id/history', (req, res) => {
  if (docStore[req.params.id]) {
    docStore[req.params.id].history = [];
  }
  console.log(`[History] Cleared for doc ${req.params.id}`);
  res.json({ ok: true });
});

// DELETE /api/docs/:id  — remove document entirely
app.delete('/api/docs/:id', async (req, res) => {
  try {
    const docId = req.params.id;
    const delRes = await pool.query('DELETE FROM documents WHERE id = $1', [docId]);
    if (delRes.rowCount === 0) {
      return res.status(404).json({ error: 'Not found.' });
    }
    delete docStore[docId];
    console.log(`[Document] Deleted ${docId}`);
    res.json({ ok: true });
  } catch (err) {
    console.error('Delete document error:', err);
    res.status(500).json({ error: 'Failed to delete document.' });
  }
});

// ── Start ─────────────────────────────────────────────────────────────────────
initDB();

app.listen(PORT, () => {
  console.log(`\n✅  PDF Q&A Assistant running at http://localhost:${PORT}`);
  console.log(`    Model: ${MODEL_PRIMARY} → fallback: ${MODEL_FALLBACK} (Google Gemini)\n`);
});
