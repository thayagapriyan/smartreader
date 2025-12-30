# SmartReader (MVP)

Summarize a PDF into key points after an explicit user click. Core features implemented per `idea.md`.

## Features
- Upload a PDF file.
- Server reads the PDF and extracts text.
- User must click "Show key points" to reveal the summary.
- Simple landing page with clean colors.

## Tech stack
- Python 3.10+
- FastAPI + Uvicorn
- PyPDF2 for PDF text extraction

## Quick start
```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn backend.main:app --reload --port 8000
```
Then open http://localhost:8000 in your browser.

## How it works
- POST `/api/summarize` with multipart file field `file` (PDF).
- Backend extracts text and returns the first 6 sentences as key points (placeholder; swap with an LLM later).
- Root `/` serves a minimal UI: upload, then click to show points.

## Notes / next steps
- Replace the naive summarizer with an LLM call (e.g., Azure OpenAI) while keeping the schema.
- Harden validation (file size/type limits, auth) if deploying.
- Add tests (FastAPI TestClient) and linting (ruff/black) for CI readiness.
