import io
import math
import os
import re
import asyncio
from typing import List

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from PyPDF2 import PdfReader

app = FastAPI(title="SmartReader", version="0.1.0")

# Allow browser-based access during local development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


def _extract_text_from_pdf(file_bytes: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        pages_text: List[str] = []
        for page in reader.pages:
            page_text = page.extract_text() or ""
            pages_text.append(page_text)
        return "\n".join(pages_text).strip()
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=400, detail=f"Could not read PDF: {exc}")


def _summarize(text: str, max_points: int = 6) -> List[str]:
  """Lightweight extractive summary using TF-IDF-style sentence scoring."""

  if not text:
    return []

  sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
  if not sentences:
    return []

  tokenized = [re.findall(r"[A-Za-z0-9']+", s.lower()) for s in sentences]

  df = {}
  for words in tokenized:
    for w in set(words):
      df[w] = df.get(w, 0) + 1

  total_sentences = len(sentences)

  def sentence_score(words: List[str]) -> float:
    if not words:
      return 0.0
    tf = {}
    for w in words:
      tf[w] = tf.get(w, 0) + 1
    score = 0.0
    for w, count in tf.items():
      idf = math.log((1 + total_sentences) / (1 + df.get(w, 1))) + 1
      score += (count / len(words)) * idf
    return score

  scored = [(sentence_score(words), idx, sentences[idx]) for idx, words in enumerate(tokenized)]

  scored.sort(key=lambda x: (-x[0], x[1]))
  top = scored[:max_points]
  top.sort(key=lambda x: x[1])

  return [s for _, _, s in top]


async def _summarize_llm(text: str, max_points: int = 6) -> List[str]:
    """Optional LLM-based summary. Requires OPENAI_API_KEY and openai package."""

    if not text:
        return []

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=400, detail="LLM not configured (missing OPENAI_API_KEY)")

    # Let users override model via env var.
    model = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")

    try:
        from openai import OpenAI  # type: ignore
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=500, detail=f"OpenAI client not available: {exc}")

    client = OpenAI(api_key=api_key)

    prompt = (
      "You extract key points from documents and return clean, readable lines. "
      "If the document is a flight itinerary or travel booking, prioritize structured travel details "
      "(traveler name(s), booking reference/PNR, flight numbers, dates, departure/arrival airports/cities, times, terminals, seats, baggage, "
      "and important notes). "
      f"Return up to {max_points} lines. "
      "Each key point must be on its own line. "
      "Do not add numbering, bullets, markdown, or headings. "
      "Keep each line short and specific."
    )

    try:
        response = await asyncio.to_thread(
            client.chat.completions.create,
            model=model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": text[:12000]},
            ],
        )
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=502, detail=f"LLM summarization failed: {exc}")

    content = response.choices[0].message.content if response.choices else ""
    lines = [ln.strip(" -•\t") for ln in (content or "").splitlines() if ln.strip()]
    return lines[:max_points]


@app.post("/api/summarize")
async def summarize(file: UploadFile = File(...), use_llm: bool = Form(False)) -> JSONResponse:
    if file.content_type not in {"application/pdf", "application/octet-stream"}:
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    file_bytes = await file.read()
    text = _extract_text_from_pdf(file_bytes)

    llm_used = False
    warning = None
    if use_llm:
      try:
        points = await _summarize_llm(text)
        llm_used = True
      except HTTPException as exc:
        # Graceful fallback: if LLM is not configured/available, still return a usable summary.
        warning = exc.detail
        points = _summarize(text)
    else:
      points = _summarize(text)

    response = {
        "file_name": file.filename,
        "points": points,
        "count": len(points),
      "llm_used": llm_used,
      "warning": warning,
    }
    return JSONResponse(response)


@app.get("/")
async def root() -> HTMLResponse:
    html = """
    <!doctype html>
    <html lang=\"en\">
    <head>
      <meta charset=\"utf-8\" />
      <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
      <title>SmartReader</title>
      <link rel=\"preconnect\" href=\"https://fonts.googleapis.com\" />
      <link rel=\"preconnect\" href=\"https://fonts.gstatic.com\" crossorigin />
      <link href=\"https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&display=swap\" rel=\"stylesheet\" />
      <style>
        :root {
          --bg: #0b1224;
          --panel: rgba(255, 255, 255, 0.06);
          --border: rgba(255, 255, 255, 0.12);
          --text: #e2e8f0;
          --muted: #94a3b8;
          --accent: linear-gradient(135deg, #60a5fa, #818cf8, #c084fc);
          --shadow: 0 30px 80px rgba(0, 0, 0, 0.35);
        }
        * { box-sizing: border-box; }
        body {
          margin: 0;
          min-height: 100vh;
          font-family: 'Space Grotesk', 'Segoe UI', sans-serif;
          background: radial-gradient(circle at 20% 20%, rgba(96, 165, 250, 0.14), transparent 35%),
                      radial-gradient(circle at 80% 0%, rgba(192, 132, 252, 0.18), transparent 30%),
                      var(--bg);
          color: var(--text);
          display: flex;
          align-items: center;
          justify-content: center;
          padding: 2rem;
        }
        .frame {
          width: min(960px, 100%);
          position: relative;
        }
        .glow {
          position: absolute;
          inset: -120px;
          background: conic-gradient(from 120deg, rgba(96, 165, 250, 0.15), rgba(129, 140, 248, 0.15), rgba(192, 132, 252, 0.15), rgba(96, 165, 250, 0.15));
          filter: blur(120px);
          opacity: 0.9;
          z-index: 0;
        }
        .card {
          position: relative;
          z-index: 1;
          background: var(--panel);
          border: 1px solid var(--border);
          border-radius: 24px;
          padding: 28px;
          box-shadow: var(--shadow);
          backdrop-filter: blur(12px);
        }
        .eyebrow {
          display: inline-flex;
          align-items: center;
          gap: 10px;
          padding: 6px 12px;
          border-radius: 999px;
          background: rgba(255, 255, 255, 0.06);
          border: 1px solid var(--border);
          font-size: 0.9rem;
          color: var(--muted);
          letter-spacing: 0.02em;
        }
        .pill-dot {
          width: 10px;
          height: 10px;
          border-radius: 999px;
          background: linear-gradient(135deg, #60a5fa, #c084fc);
          box-shadow: 0 0 0 6px rgba(96, 165, 250, 0.15);
        }
        h1 {
          margin: 12px 0 6px;
          font-size: clamp(2.1rem, 4vw, 2.6rem);
          letter-spacing: -0.02em;
        }
        p.lead {
          margin: 0 0 20px;
          color: var(--muted);
          font-size: 1rem;
          line-height: 1.7;
        }
        .upload {
          margin-top: 14px;
          border: 1.5px dashed rgba(255, 255, 255, 0.24);
          border-radius: 18px;
          padding: 18px;
          display: grid;
          grid-template-columns: auto 1fr;
          gap: 14px;
          align-items: center;
          background: rgba(255, 255, 255, 0.03);
          transition: border-color 0.2s ease, background 0.2s ease, box-shadow 0.2s ease;
          position: relative;
          overflow: hidden;
        }
        .upload::after {
          content: "";
          position: absolute;
          inset: -40%;
          background: conic-gradient(from 45deg, rgba(96, 165, 250, 0.08), rgba(192, 132, 252, 0.1), rgba(96, 165, 250, 0.08));
          filter: blur(90px);
          opacity: 0;
          transition: opacity 0.2s ease;
          pointer-events: none;
        }
        .upload:hover,
        .upload.drag {
          border-color: rgba(129, 140, 248, 0.9);
          background: rgba(255, 255, 255, 0.05);
          box-shadow: 0 18px 38px rgba(0, 0, 0, 0.25);
        }
        .upload:hover::after,
        .upload.drag::after { opacity: 1; }
        .upload-icon {
          position: relative;
          width: 60px;
          height: 60px;
          border-radius: 18px;
          background: rgba(255, 255, 255, 0.08);
          border: 1px solid rgba(255, 255, 255, 0.12);
          display: grid;
          place-items: center;
          overflow: hidden;
        }
        .upload-icon::before {
          content: "";
          position: absolute;
          inset: 4px;
          border-radius: 14px;
          background: var(--accent);
          opacity: 0.9;
          filter: blur(0px);
        }
        .upload-icon::after {
          content: "";
          position: absolute;
          inset: 0;
          border-radius: 18px;
          background: radial-gradient(circle at 30% 30%, rgba(255, 255, 255, 0.18), transparent 50%);
        }
        .upload-mark {
          position: relative;
          z-index: 1;
          color: #0b1224;
          font-weight: 800;
          font-size: 1.05rem;
          letter-spacing: 0.08em;
          text-transform: uppercase;
        }
        .upload-copy { font-size: 0.95rem; color: var(--text); }
        .upload-copy small { color: var(--muted); display: block; margin-top: 4px; }
        .controls { margin-top: 16px; display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
        .btn {
          background: var(--accent);
          color: #0b1224;
          border: none;
          padding: 0.8rem 1.25rem;
          border-radius: 14px;
          cursor: pointer;
          font-size: 1rem;
          font-weight: 700;
          letter-spacing: 0.01em;
          transition: transform 0.15s ease, box-shadow 0.15s ease, opacity 0.2s ease;
          box-shadow: 0 10px 25px rgba(129, 140, 248, 0.35);
        }
        .btn:hover { transform: translateY(-1px); box-shadow: 0 18px 36px rgba(129, 140, 248, 0.38); }
        .btn:active { transform: translateY(0); }
        .btn:disabled { opacity: 0.55; cursor: not-allowed; box-shadow: none; }
        .status { margin-top: 14px; color: var(--muted); min-height: 20px; }
        ul { margin-top: 16px; padding-left: 0; list-style: none; line-height: 1.6; color: var(--text); }
      </style>
    </head>
    <body>
      <div class=\"frame\">
        <div class=\"glow\"></div>
        <div class=\"card\">
          <div class=\"eyebrow\"><span class=\"pill-dot\"></span>SmartReader  PDF to key points</div>
          <h1>Readable summaries on tap.</h1>
          <p class=\"lead\">Upload your PDF, process it, then reveal concise points only when you choose.</p>
          <div class=\"upload\" id=\"upload-area\">
            <div class=\"upload-icon\"><span class=\"upload-mark\">UP</span></div>
            <label class=\"upload-copy\" for=\"file-input\">
              Drop or pick a PDF to get started
              <small>Max ~10MB · PDFs only</small>
            </label>
            <input type=\"file\" id=\"file-input\" accept=\"application/pdf\" style=\"display:none;\" />
          </div>
          <div class="controls">
            <button class="btn" id="upload-btn">Upload</button>
            <button class="btn" id="show-btn" disabled>Show key points</button>
            <label style="display:flex; align-items:center; gap:8px; color: var(--muted); font-size:0.95rem;">
              <input type="checkbox" id="use-llm" checked />
              Use LLM (needs OPENAI_API_KEY)
            </label>
          </div>
          <div id=\"status\" class=\"status\"></div>
          <ul id=\"points\"></ul>
        </div>
      </div>
      <script>
        const uploadBtn = document.getElementById('upload-btn');
        const showBtn = document.getElementById('show-btn');
        const fileInput = document.getElementById('file-input');
        const uploadArea = document.getElementById('upload-area');
        const useLlm = document.getElementById('use-llm');
        const statusEl = document.getElementById('status');
        const pointsEl = document.getElementById('points');

        const MAX_SIZE_BYTES = 10 * 1024 * 1024; // ~10MB guard

        let cachedResponse = null;

        const setStatus = (msg) => {
          statusEl.textContent = msg;
        };

        const validateFile = (file) => {
          if (!file) return 'Please select a PDF file first.';
          if (file.type !== 'application/pdf' && file.type !== 'application/octet-stream') {
            return 'Only PDF files are supported.';
          }
          if (file.size > MAX_SIZE_BYTES) {
            return 'File is too large (max ~10MB).';
          }
          return null;
        };

        const handleFile = (file) => {
          const validationError = validateFile(file);
          if (validationError) {
            setStatus(validationError);
            fileInput.value = '';
            showBtn.disabled = true;
            cachedResponse = null;
            pointsEl.innerHTML = '';
            return null;
          }
          const dt = new DataTransfer();
          dt.items.add(file);
          fileInput.files = dt.files;
          setStatus(`Ready: ${file.name}`);
          return file;
        };

        uploadArea.addEventListener('click', () => fileInput.click());

        uploadArea.addEventListener('dragover', (e) => {
          e.preventDefault();
          uploadArea.classList.add('drag');
        });

        uploadArea.addEventListener('dragleave', () => {
          uploadArea.classList.remove('drag');
        });

        uploadArea.addEventListener('drop', (e) => {
          e.preventDefault();
          uploadArea.classList.remove('drag');
          const file = e.dataTransfer.files[0];
          handleFile(file);
        });

        fileInput.addEventListener('change', (e) => {
          const file = e.target.files[0];
          handleFile(file);
        });

        uploadBtn.onclick = async () => {
          const file = fileInput.files[0];
          const validationError = validateFile(file);
          if (validationError) {
            setStatus(validationError);
            return;
          }
          setStatus('Uploading and summarizing...');
          pointsEl.innerHTML = '';
          showBtn.disabled = true;

          const formData = new FormData();
          formData.append('file', file);
          formData.append('use_llm', useLlm.checked ? 'true' : 'false');

          try {
            const res = await fetch('/api/summarize', {
              method: 'POST',
              body: formData,
            });
            if (!res.ok) {
              const error = await res.json();
              throw new Error(error.detail || 'Upload failed');
            }
            cachedResponse = await res.json();
            const mode = cachedResponse.llm_used ? 'LLM' : 'Basic';
            const warning = cachedResponse.warning ? ` (${cachedResponse.warning})` : '';
            setStatus(`Processed ${cachedResponse.count} points for ${cachedResponse.file_name} [${mode}]${warning}`);
            showBtn.disabled = false;
          } catch (err) {
            setStatus(err.message);
          }
        };

        showBtn.onclick = () => {
          if (!cachedResponse) {
            setStatus('Upload a file first.');
            return;
          }
          pointsEl.innerHTML = '';
          cachedResponse.points.forEach((p, idx) => {
            const li = document.createElement('li');
            li.textContent = p ? `${idx + 1}. ${p}` : `${idx + 1}. [No content]`;
            pointsEl.appendChild(li);
          });
          setStatus('Key points displayed.');
          showBtn.disabled = true;
        };
      </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html)
