# Deployment Guide

This guide covers local execution, Docker Compose deployment, and cloud hosting preparation for Document Intelligence RAG.

## 1. Local Execution (Windows PowerShell)

### Prerequisites
- Python 3.11+
- Virtual environment at `.venv` with dependencies installed
- `.env` configured with `GEMINI_API_KEY`

### Step 1: Ingest initial corpus (optional, or upload via UI)
```powershell
.\.venv\Scripts\python.exe scripts/ingest_corpus.py data/raw/rbi_kyc_master_direction_2016.pdf
```

### Step 2: Start FastAPI Backend (Terminal 1)
```powershell
.\.venv\Scripts\uvicorn.exe docintel.api.app:app --host 0.0.0.0 --port 8000
```
Swagger UI is available at `http://localhost:8000/docs` and health check at `http://localhost:8000/health`.

### Step 3: Start Streamlit Frontend (Terminal 2)
```powershell
.\.venv\Scripts\streamlit.exe run src/docintel/ui/streamlit_app.py --server.port 8501
```
Open `http://localhost:8501` in your browser.

---

## 2. Docker & Docker Compose Execution

> Ensure Docker Desktop is installed and running before executing these commands.

### Build and start services (Windows PowerShell)
```powershell
docker compose build
docker compose up -d
```

### Verify running containers and health
```powershell
docker compose ps
Invoke-RestMethod http://localhost:8000/health
```

### View logs / stop services
```powershell
docker compose logs -f
docker compose down
```

### Persistent Storage Mapping
- `./data` on the host is mounted to `/app/data` in the `backend` container, persisting:
  - `/app/data/chroma` (ChromaDB vector index)
  - `/app/data/docintel.db` (SQLite documents, chunks, sessions, and messages)
  - `/app/data/raw` (uploaded documents)
- Named volume `hf_cache` caches downloaded Hugging Face models across container restarts.

---

## 3. Cloud Hosting Preparation (Render / Railway / Fly.io)

Because the system uses persistent local storage (ChromaDB + SQLite) and CPU-only PyTorch (~1.5–2 GB RAM peak with both models loaded), deploy on a container-friendly PaaS supporting persistent disks (e.g., **Render**, **Railway**, or a **VPS / EC2 / GCP Cloud Run + GCS/VM**):

### Recommended Split Architecture (Render / Railway)
1. **Backend Web Service (Docker)**:
   - Dockerfile: `Dockerfile`
   - Start command: `uvicorn docintel.api.app:app --host 0.0.0.0 --port $PORT`
   - Persistent Disk mount: `/app/data` (minimum 1 GB)
   - Minimum RAM recommended: **2 GB RAM** (1 GB may OOM when both SentenceTransformer and CrossEncoder are loaded simultaneously).
   - Required Environment Variables:
     - `GEMINI_API_KEY` (secret)
     - `GEMINI_MODEL=gemini-2.5-flash`
     - `DOCINTEL_API_TOKEN` (set a strong random bearer token in production)
     - `CHROMA_DIR=/app/data/chroma`
     - `SQLITE_DB_PATH=/app/data/docintel.db`
     - `RAW_DIR=/app/data/raw`
   - Health check path: `/health`

2. **Frontend Web Service (Streamlit Community Cloud or Docker Service)**:
   - Command: `streamlit run src/docintel/ui/streamlit_app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
   - Environment Variables:
     - `API_BASE_URL=https://<your-backend-service-url>`
     - `DOCINTEL_API_TOKEN=<matching-bearer-token>`
   - Do **not** set `GEMINI_API_KEY` on the frontend service; only the backend needs it.

### Post-Deployment Verification Checklist
1. `GET https://<backend>/health` returns `200 OK` with `"status": "ok"` and `"gemini_configured": true`.
2. Open frontend URL, upload a sample `.txt` or `.pdf`, confirm chunk count appears in sidebar.
3. Ask a grounded question and verify citations render with exact file name and page number.
4. Ask an out-of-scope question and verify exact refusal `"I could not find this in the documents"`.
