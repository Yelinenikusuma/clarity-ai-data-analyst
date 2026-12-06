# AI Data Analyst Using Natural Language

The project contains a React/Vite dashboard in `frontend/` and a FastAPI API in `backend/`. Dataset uploads are analyzed with Pandas, metadata and conversation turns are stored in MySQL, and open-ended dataset questions use Groq + Chroma retrieval-augmented generation (RAG). Exact numerical calculations remain Pandas results; the LLM does not execute Python or SQL.

## Project structure

```text
.
├── .gitignore
├── backend/
│   ├── .env.example
│   ├── requirements.txt
│   ├── app/
│   │   ├── __init__.py
│   │   ├── database.py
│   │   ├── datasets.py
│   │   ├── main.py
│   │   ├── models.py
│   │   └── rag.py
│   └── tests/
│       ├── test_datasets.py
│       └── test_rag.py
├── frontend/
│   ├── .env.example
│   ├── package.json
│   └── src/
│       ├── App.jsx
│       └── services/
│           └── api.js
└── README.md
```

## Frontend

Requirements: Node.js 20.19+ (or 22.12+) and npm.

```powershell
cd frontend
npm install
npm run dev
```

Vite prints the local URL after startup. Build with `npm run build`. The API client defaults to `http://127.0.0.1:8001`; `frontend/.env.example` can be copied to `frontend/.env` to override `VITE_API_BASE_URL`.

The existing dashboard supports CSV, XLSX, and XLS files up to 10 MB. Uploads are parsed in memory with Pandas and return a preview, metrics, and an AI-index status. Reports and exact revenue, units, category, product, city, and date calculations are derived from the uploaded file. The dashboard design and upload flow are unchanged.

## Backend setup

Requirements: Python 3.10+ and pip.

From the project root:

```powershell
py -3 -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

Set up `backend/.env` locally. If it does not exist, copy `backend/.env.example`; if it already exists, preserve its current contents and add the required settings without replacing secrets:

```text
MYSQL_HOST=127.0.0.1
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=your_local_mysql_password
GROQ_API_KEY=your_groq_api_key
CHROMA_PERSIST_DIRECTORY=chroma_data
```

Never put either credential in frontend files or commit `.env`. The checked-in example contains placeholders only. `.gitignore` excludes environment files and the local Chroma index.

Start the API from the project root:

```powershell
backend\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8001
```

Health checks are `http://127.0.0.1:8001/health` and `http://127.0.0.1:8001/db/health`; API docs are at `http://127.0.0.1:8001/docs`. CORS permits the local React development origins on port 5173. The backend creates the configured MySQL database and existing tables at startup.

### Groq and RAG behavior

- Generation uses the official Groq Python SDK and the supported `llama-3.3-70b-versatile` chat model. Groq requests use a 30-second timeout with retries disabled.
- The chat request also has a 120-second browser deadline, after which the pending UI state is cleared and the user sees a timeout message.
- Embeddings use ChromaDB's local `all-MiniLM-L6-v2` ONNX embedding function; Groq chat models are not used to create embeddings. The first upload may download this model into Chroma's local cache.
- The Groq-backed index uses a versioned collection so legacy Gemini vectors with a different dimension remain isolated. Existing datasets are lazily reindexed from the file supplied to `/datasets/ask`.
- Context is built from a dataset summary and bounded row chunks. ChromaDB stores vectors locally under `backend/chroma_data/` by default, with both dataset ID and file fingerprint filters applied at retrieval.
- Upload creates or replaces the dataset's index. `PUT /datasets/{dataset_id}/index` safely reindexes a replacement file for that dataset and clears its old chat turns after the new index succeeds. `DELETE /datasets/{dataset_id}/index` removes only that dataset's vectors; it does not delete MySQL metadata.
- If Groq is not configured or unavailable, uploads and exact Pandas answers still work. Open-ended chat returns a clear API error.
- Chat history is loaded per dataset from the existing MySQL `ChatHistory` model and successful user/assistant turns are saved there.
- The backend sends the current question, retrieved dataset context, and recent conversation turns to Groq for generation. Do not submit data you are not authorized to send to that provider.
- Dataset context is capped at 512 chunks and 4,000 characters per chunk. If indexing reaches that limit, the upload response identifies the index as partial; Pandas calculations continue to use the full uploaded file.
- The current project has a shared demo workspace identity, not user authentication. Dataset checks isolate datasets under that existing demo user; do not treat it as production authentication.

## Tests

Backend tests mock Groq API calls and use an isolated vector collection:

```powershell
cd backend
.venv\Scripts\python.exe -m unittest discover -s tests
```

Frontend production build:

```powershell
cd frontend
npm run build
```

Automated tests do not make live Groq requests. Configure a valid local `GROQ_API_KEY` and upload a dataset to verify live provider availability.
