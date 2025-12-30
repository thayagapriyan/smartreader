import io
import re
from typing import List

from fastapi import FastAPI, File, UploadFile, HTTPException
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
    # Naive extractive summary: first N sentences after cleaning. Replace with LLM later.
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    cleaned = [s.strip() for s in sentences if len(s.strip()) > 0]
    return cleaned[:max_points]


@app.post("/api/summarize")
async def summarize(file: UploadFile = File(...)) -> JSONResponse:
    if file.content_type not in {"application/pdf", "application/octet-stream"}:
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    file_bytes = await file.read()
    text = _extract_text_from_pdf(file_bytes)
    points = _summarize(text)

    response = {
        "file_name": file.filename,
        "points": points,
        "count": len(points),
    }
    return JSONResponse(response)


# Simple landing page for quick manual testing without a separate front-end server.
@app.get("/")
async def root() -> HTMLResponse:
    html = """
    <!doctype html>
    <html lang=\"en\">
    <head>
      <meta charset=\"utf-8\" />
      <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
      <title>SmartReader</title>
      <style>
        body { font-family: 'Segoe UI', sans-serif; max-width: 800px; margin: 2rem auto; padding: 1rem; color: #0f172a; }
        h1 { color: #0f172a; }
        .card { border: 1px solid #e2e8f0; border-radius: 12px; padding: 1.5rem; box-shadow: 0 10px 30px rgba(15, 23, 42, 0.08); }
        .upload { border: 2px dashed #94a3b8; border-radius: 12px; padding: 1rem; text-align: center; }
        .btn { background: linear-gradient(135deg, #2563eb, #1e3a8a); color: white; border: none; padding: 0.75rem 1.2rem; border-radius: 10px; cursor: pointer; font-size: 1rem; }
        .btn:disabled { opacity: 0.6; cursor: not-allowed; }
        ul { line-height: 1.5; }
      </style>
    </head>
    <body>
      <div class=\"card\">
        <h1>SmartReader</h1>
        <p>Upload a PDF, then click "Show key points" to view a quick summary.</p>
        <div class=\"upload\">
          <input type=\"file\" id=\"file-input\" accept=\"application/pdf\" />
        </div>
        <div style=\"margin-top:1rem; display:flex; gap:0.5rem;\">
          <button class=\"btn\" id=\"upload-btn\">Upload</button>
          <button class=\"btn\" id=\"show-btn\" disabled>Show key points</button>
        </div>
        <div id=\"status\" style=\"margin-top:1rem; color:#0f172a;\"></div>
        <ul id=\"points\" style=\"margin-top:1rem;\"></ul>
      </div>
      <script>
        const uploadBtn = document.getElementById('upload-btn');
        const showBtn = document.getElementById('show-btn');
        const fileInput = document.getElementById('file-input');
        const statusEl = document.getElementById('status');
        const pointsEl = document.getElementById('points');

        let cachedResponse = null;

        uploadBtn.onclick = async () => {
          const file = fileInput.files[0];
          if (!file) {
            statusEl.textContent = 'Please select a PDF file first.';
            return;
          }
          statusEl.textContent = 'Uploading and summarizing...';
          pointsEl.innerHTML = '';
          showBtn.disabled = true;

          const formData = new FormData();
          formData.append('file', file);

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
            statusEl.textContent = `Processed ${cachedResponse.count} points for ${cachedResponse.file_name}`;
            showBtn.disabled = false;
          } catch (err) {
            statusEl.textContent = err.message;
          }
        };

        showBtn.onclick = () => {
          if (!cachedResponse) {
            statusEl.textContent = 'Upload a file first.';
            return;
          }
          pointsEl.innerHTML = '';
          cachedResponse.points.forEach((p, idx) => {
            const li = document.createElement('li');
            li.textContent = p ? `${idx + 1}. ${p}` : `${idx + 1}. [No content]`;
            pointsEl.appendChild(li);
          });
          statusEl.textContent = 'Key points displayed.';
          showBtn.disabled = true;
        };
      </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html)
