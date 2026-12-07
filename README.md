# AI Data Analyst Using Natural Language

The project contains a React/Vite dashboard in `frontend/` and a FastAPI API in `backend/`. Dataset uploads are profiled with Pandas, metadata and conversation turns are stored in MySQL, and dataset questions use Groq to interpret a constrained query plan or explain retrieved Chroma context. Exact calculations are executed by Pandas against the selected upload; the LLM does not execute Python or SQL.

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
│   │   ├── dataset_query.py
│   │   ├── datasets.py
│   │   ├── main.py
│   │   ├── models.py
│   │   └── rag.py
│   └── tests/
│       ├── test_database.py
│       ├── test_dataset_query.py
│       ├── test_datasets.py
│       ├── test_main.py
│       └── test_rag.py
├── frontend/
│   ├── .env.example
│   ├── package.json
│   ├── vercel.json
│   └── src/
│       ├── App.jsx
│       └── services/
│           └── api.js
├── render.yaml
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

The existing dashboard supports CSV, XLSX, and XLS files up to 10 MB. Uploads are parsed in memory with Pandas, saved under `UPLOAD_STORAGE_DIRECTORY`, and return a preview, metrics, and an AI-index status. Reports and exact revenue, units, category, product, city, and date calculations are derived from the uploaded file. The dashboard design and upload flow are unchanged.

## Backend setup

Requirements: Python 3.10+ and pip.

From the project root:

```powershell
py -3 -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

Set up `backend/.env` locally. If it does not exist, copy [backend/.env.example](./backend/.env.example); if it already exists, preserve its current contents and add the required settings without replacing secrets:

```text
MYSQL_HOST=127.0.0.1
MYSQL_PORT=3306
MYSQL_DATABASE=ai_data_analyst
MYSQL_USER=root
MYSQL_PASSWORD=your_local_mysql_password
MYSQL_CREATE_DATABASE=true
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
GROQ_API_KEY=your_groq_api_key
CHROMA_PERSIST_DIRECTORY=chroma_data
UPLOAD_STORAGE_DIRECTORY=uploads
```

Never put either credential in frontend files or commit `.env`. The checked-in example contains placeholders only. `.gitignore` excludes environment files and the local Chroma index.

Start the API from the project root:

```powershell
backend\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8001
```

Health checks are `http://127.0.0.1:8001/health` and `http://127.0.0.1:8001/db/health`; API docs are at `http://127.0.0.1:8001/docs`. CORS permits the local React development origins on port 5173. The backend creates the configured MySQL database and existing tables at startup.

## Production deployment

The repository includes a Render Blueprint in [render.yaml](./render.yaml) and Vercel configuration in [frontend/vercel.json](./frontend/vercel.json). Deployment is not automatic: connect the repository to each provider and configure the required environment variables.

### Render backend

1. Create a Render Web Service from this repository using the Blueprint. The service uses `backend/` as its root, installs `backend/requirements.txt`, starts Uvicorn on Render's `$PORT`, and checks `/health`.
2. Attach a paid Render persistent disk mounted at `/var/data`. The Blueprint allocates 10 GB and points both ChromaDB and uploaded dataset files to subdirectories on that disk. Render's service filesystem is otherwise ephemeral. The disk is attached to one service instance; do not scale this disk-backed service horizontally without migrating storage to a shared service.
3. Use an already-created managed MySQL database and set the variables listed below. `MYSQL_CREATE_DATABASE=false` skips `CREATE DATABASE`; startup still connects to `MYSQL_DATABASE` and creates the existing SQLAlchemy tables there. Ensure the provider allows connections from Render and configure its required TLS/network settings.
4. Set `CORS_ORIGINS` to the exact Vercel production origin, plus any stable preview or custom-domain origins that need access. Separate origins with commas and do not include trailing slashes.

Required Render environment variables:

| Variable | Value |
| --- | --- |
| `MYSQL_HOST` | Managed MySQL host |
| `MYSQL_PORT` | Managed MySQL port, commonly `3306` |
| `MYSQL_DATABASE` | Existing database name |
| `MYSQL_USER` | Database user |
| `MYSQL_PASSWORD` | Database password; enter in Render's environment settings |
| `MYSQL_CREATE_DATABASE` | `false` for managed MySQL |
| `GROQ_API_KEY` | Groq API key; enter in Render's environment settings |
| `CORS_ORIGINS` | Comma-separated Vercel site origins |
| `CHROMA_PERSIST_DIRECTORY` | `/var/data/chroma` |
| `UPLOAD_STORAGE_DIRECTORY` | `/var/data/uploads` |

Render supplies `PORT`; do not set it manually. The local default for `MYSQL_CREATE_DATABASE` is `true`, preserving the existing local database-creation behavior. Set it to `false` only when the target database already exists and the MySQL account cannot create databases.

### Vercel frontend

1. Import the repository into Vercel and set **Root Directory** to `frontend`.
2. Use `npm run build` as the build command and `dist` as the output directory; these are defined in the Vercel configuration. The rewrite serves the React SPA for deep links.
3. Add `VITE_API_BASE_URL` in Vercel's project environment settings for Production (and Preview if used), set to the Render API origin, for example `https://your-service.onrender.com` with no trailing slash. Production builds intentionally have no localhost API fallback.
4. Add the deployed Vercel origin to Render's `CORS_ORIGINS`, then redeploy the backend if it changes.

The Vite development server retains its localhost API default. `VITE_API_BASE_URL` is embedded into the frontend at build time; it is a public API URL, not a place for credentials. Never put database or Groq secrets in Vercel variables prefixed with `VITE_`.

### Persistent uploads and ChromaDB

Uploads are stored as files under `UPLOAD_STORAGE_DIRECTORY` and their metadata remains in the existing MySQL table. ChromaDB writes its index under `CHROMA_PERSIST_DIRECTORY`. On Render, both must point inside the attached persistent disk as shown above; otherwise those files are lost when an instance is replaced. Back up managed MySQL and the Render disk independently. The current frontend does not restore a selected dataset into the chat after a browser refresh; the persisted files remain on the backend disk, but reopening datasets in the UI would require a separate dataset-list/restore feature.

### Groq and RAG behavior

- Generation uses the official Groq Python SDK and the supported `llama-3.3-70b-versatile` chat model. Groq requests use a 30-second timeout with retries disabled.
- The chat request also has a 120-second browser deadline, after which the pending UI state is cleared and the user sees a timeout message.
- Embeddings use ChromaDB's local `all-MiniLM-L6-v2` ONNX embedding function; Groq chat models are not used to create embeddings. The first upload may download this model into Chroma's local cache.
- The Groq-backed index uses a versioned collection so legacy Gemini vectors with a different dimension remain isolated. Existing datasets are lazily reindexed from the file supplied to `/datasets/ask`.
- Upload responses include a dynamic profile of each uploaded column, its inferred data type, missing and unique counts, examples, and numeric summaries.
- For generic calculations, Groq maps a question to a validated allowlisted plan (aggregation, filtering, sorting, grouping, or category counts). The backend verifies every referenced column and performs the operation with Pandas; model output is never executed as code.
- Context is built from the dynamic profile and bounded row chunks. Explanatory answers use Chroma retrieval; dataset ID and file fingerprint filters are applied at retrieval.
- Upload creates or replaces the dataset's index. `PUT /datasets/{dataset_id}/index` safely reindexes a replacement file for that dataset and clears its old chat turns after the new index succeeds. `DELETE /datasets/{dataset_id}/index` removes only that dataset's vectors; it does not delete MySQL metadata.
- If Groq is not configured or unavailable, uploads and supported exact Pandas answers still work. Questions that require Groq interpretation or explanation return a clear API error.
- Chat history is loaded per dataset from the existing MySQL `ChatHistory` model and successful user/assistant turns are saved there.
- The backend sends the current question, a bounded dataset profile, and recent conversation turns to Groq for query interpretation. Explanatory answers also send retrieved dataset context and exact Pandas results. Do not submit data you are not authorized to send to that provider.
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
