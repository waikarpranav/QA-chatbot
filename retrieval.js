/**
 * retrieval.js
 * ------------
 * TF-IDF + cosine-similarity retrieval engine.
 *
 * We avoid any external vector DB. Each chunk gets a sparse TF-IDF vector.
 * At query time we score every chunk against the query vector and return
 * the top-k most relevant chunks.
 *
 * Why TF-IDF?  The Anthropic API does not expose an embeddings endpoint;
 * using a third-party embeddings service would add another API key and
 * dependency.  TF-IDF is well understood, zero-dependency, and fast enough
 * for PDF-scale corpora (thousands of chunks).
 */

'use strict';

// ── Tokenisation ──────────────────────────────────────────────────────────────

const STOP_WORDS = new Set([
  'a','an','and','are','as','at','be','been','being','but','by','do','does',
  'for','from','had','has','have','he','her','his','how','i','if','in','is',
  'it','its','me','my','no','not','of','on','or','our','she','so','than',
  'that','the','their','them','then','there','they','this','to','up','us',
  'was','we','were','what','when','which','who','will','with','you','your',
]);

function tokenise(text) {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter(t => t.length > 1 && !STOP_WORDS.has(t));
}

// ── TF helpers ────────────────────────────────────────────────────────────────

function termFreq(tokens) {
  const tf = {};
  for (const t of tokens) tf[t] = (tf[t] || 0) + 1;
  return tf;
}

// ── Build index ───────────────────────────────────────────────────────────────

/**
 * Build a retrieval index from an array of chunk objects.
 * Each chunk must have: { text, pages }
 * Returns an index object to be stored in memory alongside the doc.
 */
function buildIndex(chunks) {
  // Tokenise every chunk and compute term frequencies.
  const tokenised = chunks.map(c => tokenise(c.text));
  const tfs       = tokenised.map(termFreq);

  // Document frequency: how many chunks contain each term.
  const df = {};
  for (const tokens of tokenised) {
    for (const t of new Set(tokens)) {
      df[t] = (df[t] || 0) + 1;
    }
  }

  // Notice we deleted all the IDF and Vector math!
  // We just return the raw counts so server.js can insert them.
  return { chunks, tfs, df };
}

// ── Cosine similarity ─────────────────────────────────────────────────────────

function dotProduct(a, b) {
  // Iterate over the smaller map for speed.
  const [small, big] = Object.keys(a).length < Object.keys(b).length
    ? [a, b] : [b, a];
  let dot = 0;
  for (const [t, v] of Object.entries(small)) {
    if (big[t]) dot += v * big[t];
  }
  return dot;
}

function magnitude(vec) {
  let sum = 0;
  for (const v of Object.values(vec)) sum += v * v;
  return Math.sqrt(sum);
}

function cosineSim(a, b) {
  const mag = magnitude(a) * magnitude(b);
  return mag === 0 ? 0 : dotProduct(a, b) / mag;
}

module.exports = { buildIndex };
