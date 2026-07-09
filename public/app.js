/**
 * app.js — PDF Q&A Assistant frontend
 *
 * Handles: upload, sidebar, Q&A chat, citation display, conversation memory,
 * 429 rate-limit messaging, structured markdown rendering.
 */

'use strict';

// ── State ─────────────────────────────────────────────────────────────────────

const state = {
  docs:          {},    // id → { id, name, pageCount, chunkCount }
  activeDocId:   null,
  chatHistories: {},    // docId → [ { role, content, citations?, warning?, isError? } ]
  isAsking:      false,
};

// ── DOM refs ──────────────────────────────────────────────────────────────────

const $ = id => document.getElementById(id);

const docList        = $('docList');
const emptyState     = $('emptyState');
const docCount       = $('docCount');
const dropZone       = $('dropZone');
const fileInput      = $('fileInput');
const uploadInner    = dropZone;
const uploadProgress = $('uploadProgress');
const progressLabel  = $('progressLabel');

const welcomeScreen  = $('welcomeScreen');
const chatWorkspace  = $('chatWorkspace');
const chatDocName    = $('chatDocName');
const chatDocMeta    = $('chatDocMeta');
const messages       = $('messages');
const questionInput  = $('questionInput');
const sendBtn        = $('sendBtn');
const clearChatBtn   = $('clearChatBtn');
const toastContainer = $('toastContainer');

// ── Toast ─────────────────────────────────────────────────────────────────────

function toast(message, type = 'info', duration = 4000) {
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  const sym = { success: '✓', error: '✕', warning: '!', info: 'i' }[type] || 'i';
  el.innerHTML = `<span>${sym}</span><span>${message}</span>`;
  toastContainer.appendChild(el);
  setTimeout(() => el.remove(), duration + 300);
}

// ── Sidebar ───────────────────────────────────────────────────────────────────

function updateSidebar() {
  const ids = Object.keys(state.docs);
  docCount.textContent = ids.length;

  Array.from(docList.querySelectorAll('.doc-card')).forEach(el => el.remove());

  if (ids.length === 0) { emptyState.hidden = false; return; }
  emptyState.hidden = true;

  for (const id of ids) {
    const doc  = state.docs[id];
    const card = document.createElement('div');
    card.className = 'doc-card' + (id === state.activeDocId ? ' active' : '');
    card.dataset.id = id;
    card.innerHTML = `
      <div class="doc-card-body">
        <p class="doc-card-name" title="${escHtml(doc.name)}">${escHtml(doc.name)}</p>
        <p class="doc-card-meta">${doc.pageCount} pp. &nbsp;·&nbsp; ${doc.chunkCount} chunks</p>
      </div>
      <button class="doc-card-delete" title="Remove document" data-id="${id}">✕</button>
    `;
    card.addEventListener('click', e => {
      if (e.target.classList.contains('doc-card-delete')) return;
      activateDoc(id);
    });
    card.querySelector('.doc-card-delete').addEventListener('click', () => removeDoc(id));
    docList.appendChild(card);
  }
}

function activateDoc(id) {
  if (state.activeDocId === id) return;
  state.activeDocId = id;
  const doc = state.docs[id];

  if (!state.chatHistories[id]) state.chatHistories[id] = [];

  chatDocName.textContent = doc.name;
  chatDocMeta.textContent = `${doc.pageCount} pages · ${doc.chunkCount} chunks`;

  welcomeScreen.hidden = true;
  chatWorkspace.hidden = false;

  renderMessages(id);
  updateSidebar();
  questionInput.focus();
}

function removeDoc(id) {
  fetch(`/api/docs/${id}`, { method: 'DELETE' }).catch(() => {});
  delete state.docs[id];
  delete state.chatHistories[id];
  if (state.activeDocId === id) {
    state.activeDocId = null;
    welcomeScreen.hidden = false;
    chatWorkspace.hidden = true;
  }
  updateSidebar();
  toast('Document removed.', 'info', 2500);
}

// ── Chat rendering ────────────────────────────────────────────────────────────

function renderMessages(docId) {
  messages.innerHTML = '';
  for (const msg of (state.chatHistories[docId] || [])) renderMessage(msg);
  scrollToBottom();
}

function renderMessage(msg) {
  const wrapper = document.createElement('div');
  wrapper.className = `msg ${msg.role}`;

  // Labels: "Query" / "Response" in small-caps monospace
  const roleLabel  = msg.role === 'user' ? 'Query' : 'Response';
  let bubbleClass  = 'msg-bubble';
  if (msg.warning) bubbleClass += ' warning';
  if (msg.isError) bubbleClass += ' error-msg';

  wrapper.innerHTML = `
    <div class="msg-role">${roleLabel}</div>
    <div class="${bubbleClass}">${formatText(msg.content)}</div>
  `;

  // Citations — footnote style: "Sources: p. 12 · p. 45"
  if (msg.citations && msg.citations.length > 0) {
    const citDiv = document.createElement('div');
    citDiv.className = 'citations';

    const label = document.createElement('span');
    label.className = 'citations-label';
    label.textContent = 'Sources:';
    citDiv.appendChild(label);

    for (const page of msg.citations) {
      const tag = document.createElement('span');
      tag.className = 'citation-tag';
      tag.textContent = `p. ${page}`;
      tag.title = `Page ${page} in this document`;
      citDiv.appendChild(tag);
    }
    wrapper.appendChild(citDiv);
  }

  // "Generate Image" button — only on non-error assistant messages
  if (msg.role === 'assistant' && !msg.isError && !msg.warning) {
    const imgBtn = document.createElement('button');
    imgBtn.className = 'gen-img-btn';
    imgBtn.textContent = 'Generate image';
    imgBtn.addEventListener('click', () => generateImage(msg.content, wrapper));
    wrapper.appendChild(imgBtn);
  }

  messages.appendChild(wrapper);
}

// ── Image generation via Pollinations.AI (no API key needed) ────────────────

async function generateImage(answerText, msgWrapper) {
  // Remove existing button so it can't be clicked twice
  const btn = msgWrapper.querySelector('.gen-img-btn');
  if (btn) btn.remove();

  // Build a concise visual prompt from the answer text (first 200 chars)
  const snippet = answerText.replace(/\*\*/g, '').replace(/#+/g, '').trim().slice(0, 200);
  const prompt  = encodeURIComponent(
    `Educational illustration, clean diagram style: ${snippet}`
  );

  // Inline loading indicator
  const loadEl = document.createElement('div');
  loadEl.className = 'img-loading';
  loadEl.textContent = 'Generating image...';
  msgWrapper.appendChild(loadEl);
  scrollToBottom();

  const url = `https://image.pollinations.ai/prompt/${prompt}?width=720&height=420&nologo=true&model=flux`;

  const imgWrap = document.createElement('div');
  imgWrap.className = 'gen-img-wrap';

  const img = document.createElement('img');
  img.className = 'gen-img';
  img.alt = 'AI-generated illustration';

  img.onload = () => {
    loadEl.remove();
    imgWrap.appendChild(img);

    // Small caption + retry/dismiss controls
    const controls = document.createElement('div');
    controls.className = 'img-controls';
    controls.innerHTML = `
      <span class="img-caption">Generated via Pollinations.AI (Flux) &mdash; illustrative only</span>
      <button class="img-dismiss">Dismiss</button>
    `;
    controls.querySelector('.img-dismiss').addEventListener('click', () => {
      imgWrap.remove();
      // Re-add the generate button
      const newBtn = document.createElement('button');
      newBtn.className = 'gen-img-btn';
      newBtn.textContent = 'Generate image';
      newBtn.addEventListener('click', () => generateImage(answerText, msgWrapper));
      msgWrapper.appendChild(newBtn);
      scrollToBottom();
    });
    imgWrap.appendChild(controls);
    msgWrapper.appendChild(imgWrap);
    scrollToBottom();
  };

  img.onerror = () => {
    loadEl.remove();
    const errEl = document.createElement('div');
    errEl.className = 'img-error';
    errEl.textContent = 'Image generation failed — Pollinations.AI may be temporarily unavailable.';
    msgWrapper.appendChild(errEl);
    // Re-add button so user can retry
    const newBtn = document.createElement('button');
    newBtn.className = 'gen-img-btn';
    newBtn.textContent = 'Retry';
    newBtn.addEventListener('click', () => { errEl.remove(); generateImage(answerText, msgWrapper); });
    msgWrapper.appendChild(newBtn);
    scrollToBottom();
  };

  img.src = url;
}

function addThinkingBubble() {
  const wrapper = document.createElement('div');
  wrapper.className = 'msg assistant';
  wrapper.id = 'thinkingBubble';
  wrapper.innerHTML = `
    <div class="msg-role">Response</div>
    <div class="msg-bubble thinking">Retrieving relevant passages and composing response...</div>
  `;
  messages.appendChild(wrapper);
  scrollToBottom();
}

function removeThinkingBubble() {
  const el = $('thinkingBubble');
  if (el) el.remove();
}

function scrollToBottom() {
  messages.scrollTop = messages.scrollHeight;
}

// ── Text formatting (markdown → HTML) ────────────────────────────────────────

function escHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

/** Apply inline markdown: **bold**, *italic*, `code` */
function applyInline(escaped) {
  return escaped
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)/g, '<em>$1</em>')
    .replace(/`([^`]+)`/g, '<code>$1</code>');
}

/**
 * Convert the model's markdown-like output into clean HTML.
 * Handles: ## headings, - bullet lists, **bold**, *italic*, `code`, paragraphs.
 */
function formatText(text) {
  const lines  = text.split('\n');
  const out    = [];
  let inList   = false;
  let paraBuf  = [];

  const flushPara = () => {
    if (paraBuf.length) {
      out.push(`<p>${applyInline(paraBuf.join('<br/>'))}</p>`);
      paraBuf = [];
    }
  };

  for (const raw of lines) {
    const line    = escHtml(raw);
    const trimmed = raw.trim();

    // Heading: ## or ###
    if (/^#{1,3}\s/.test(trimmed)) {
      flushPara();
      if (inList) { out.push('</ul>'); inList = false; }
      const txt = escHtml(trimmed.replace(/^#{1,3}\s+/, ''));
      out.push(`<p class="answer-heading">${applyInline(txt)}</p>`);
      continue;
    }

    // Bullet list item: - or *
    if (/^[-*]\s/.test(trimmed)) {
      flushPara();
      if (!inList) { out.push('<ul class="answer-list">'); inList = true; }
      const txt = escHtml(trimmed.replace(/^[-*]\s+/, ''));
      out.push(`<li>${applyInline(txt)}</li>`);
      continue;
    }

    // Close list before regular content
    if (inList) { out.push('</ul>'); inList = false; }

    // Blank line: flush paragraph buffer
    if (!trimmed) {
      flushPara();
      continue;
    }

    paraBuf.push(line);
  }

  flushPara();
  if (inList) out.push('</ul>');
  return out.join('');
}

// ── Ask question ──────────────────────────────────────────────────────────────

async function askQuestion() {
  if (state.isAsking) return;
  const question = questionInput.value.trim();
  if (!question) return;
  if (!state.activeDocId) { toast('Select a document first.', 'warning'); return; }

  state.isAsking = true;
  sendBtn.disabled = true;
  questionInput.value = '';
  autoResize();

  const docId   = state.activeDocId;
  const history = state.chatHistories[docId];

  const userMsg = { role: 'user', content: question };
  history.push(userMsg);
  renderMessage(userMsg);
  addThinkingBubble();

  try {
    const resp = await fetch('/api/ask', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ docId, question }),
    });

    removeThinkingBubble();
    const data = await resp.json();

    if (!resp.ok) {
      const isRateLimit    = resp.status === 429 || data.isRateLimit;
      const isModelFallback = data.isModelFallback;
      const messageText    = isModelFallback
        ? data.error
        : (isRateLimit
          ? 'Rate limit reached — please wait a moment and try again.'
          : `${data.error || 'Request failed.'}${data.detail ? '\n\n' + data.detail : ''}`);

      const errMsg = { role: 'assistant', content: messageText, isError: !isModelFallback, warning: isModelFallback };
      history.push(errMsg);
      renderMessage(errMsg);
      toast(
        isRateLimit ? 'Rate limit — retry in a moment.' : (data.error || 'API error'),
        isRateLimit ? 'warning' : 'error'
      );
    } else {
      // Detect "not found in document" phrasing from the model
      const notFound = /do not contain enough information|not found in the document|not present in/i.test(data.answer);
      const assistantMsg = {
        role:      'assistant',
        content:   data.answer,
        citations: notFound ? [] : (data.citations || []),
        warning:   notFound,
      };
      history.push(assistantMsg);
      renderMessage(assistantMsg);
    }
  } catch (err) {
    removeThinkingBubble();
    const errMsg = { role: 'assistant', content: `Network error: ${err.message}`, isError: true };
    history.push(errMsg);
    renderMessage(errMsg);
    toast('Network error. Is the server running?', 'error');
  } finally {
    state.isAsking = false;
    sendBtn.disabled = false;
    scrollToBottom();
    questionInput.focus();
  }
}

// ── Upload ────────────────────────────────────────────────────────────────────

async function uploadFile(file) {
  if (!file) return;
  if (file.type !== 'application/pdf' && !file.name.endsWith('.pdf')) {
    toast('Only PDF files are accepted.', 'error'); return;
  }
  if (file.size > 50 * 1024 * 1024) {
    toast('File exceeds the 50 MB limit.', 'error'); return;
  }

  uploadInner.hidden    = true;
  uploadProgress.hidden = false;
  progressLabel.textContent = 'Parsing document...';

  const formData = new FormData();
  formData.append('pdf', file);

  try {
    const resp = await fetch('/api/upload', { method: 'POST', body: formData });
    const data = await resp.json();

    if (!resp.ok) {
      if (data.error === 'image_only') {
        toast(data.message, 'warning', 8000);
      } else {
        toast(data.error || 'Upload failed.', 'error');
      }
      return;
    }

    state.docs[data.id] = {
      id: data.id, name: data.name,
      pageCount: data.pageCount, chunkCount: data.chunkCount,
    };
    updateSidebar();
    activateDoc(data.id);
    toast(`"${data.name}" loaded — ${data.pageCount} pages, ${data.chunkCount} chunks.`, 'success', 5000);
  } catch (err) {
    toast('Upload failed: ' + err.message, 'error');
  } finally {
    uploadInner.hidden    = false;
    uploadProgress.hidden = true;
    fileInput.value = '';
  }
}

// ── Event listeners ───────────────────────────────────────────────────────────

fileInput.addEventListener('change', () => uploadFile(fileInput.files[0]));

dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  uploadFile(e.dataTransfer.files[0]);
});

dropZone.addEventListener('click', e => {
  const tag = e.target.tagName;
  if (tag === 'LABEL' || tag === 'INPUT') return;
  fileInput.click();
});

sendBtn.addEventListener('click', askQuestion);

questionInput.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); askQuestion(); }
});

function autoResize() {
  questionInput.style.height = 'auto';
  questionInput.style.height = Math.min(questionInput.scrollHeight, 140) + 'px';
}
questionInput.addEventListener('input', autoResize);

// Clear session: wipe both local display history and server-side conversation memory
clearChatBtn.addEventListener('click', async () => {
  if (!state.activeDocId) return;
  state.chatHistories[state.activeDocId] = [];
  messages.innerHTML = '';
  await fetch(`/api/docs/${state.activeDocId}/history`, { method: 'DELETE' }).catch(() => {});
  toast('Session cleared.', 'info', 2000);
});

// ── Init ──────────────────────────────────────────────────────────────────────

updateSidebar();
