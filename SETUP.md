# Setup and Installation

## Prerequisites

- Python 3.10+
- OpenAI API key (free tier: $5 credit)
- Pinecone API key (free serverless tier: includes 100K vectors)

## Installation

### 1. Clone and enter the directory
```bash
cd /Users/saya/health-rag-assistant
```

### 2. Create Python environment
```bash
python3 -m venv .venv
source .venv/bin/activate          # Mac/Linux
# or
.venv\Scripts\activate              # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure API keys
```bash
cp .env.example .env
# Edit .env with your keys:
# OPENAI_API_KEY=sk-...
# PINECONE_API_KEY=pcsk-...
```

## Running the system

### Step 1: Ingest knowledge base (one-time)
```bash
python -m app.ingest
# Output: Upserted 38 vectors into index 'health-rag'...
```

This chunks the 5 documents in `data/`, embeds them with OpenAI, and uploads to Pinecone.

**Options:**
- `python -m app.ingest --dry-run` — preview chunks without API calls
- `python -m app.ingest --recreate` — wipe the namespace and re-ingest

### Step 2: Start the API server
```bash
uvicorn app.main:app --reload --port 8000
```

The server starts at `http://localhost:8000`.

**Endpoints:**
- `GET /` — Chat UI (http://localhost:8000)
- `POST /ask` — Submit a question
- `GET /health` — Server status
- `GET /logs` — View research log as JSON

### Step 3: Test the system

#### Option A: Use the chat UI
Open http://localhost:8000 in your browser and type a question.

#### Option B: Run the 12 required test cases
In another terminal:
```bash
python scripts/run_test_cases.py
```

This runs all 12 test questions, logs results to `logs/research_log.db`, and exports to `logs/sample_research_log.json`.

#### Option C: Manual curl test
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What is HFpEF?"}'
```

### Step 4: View the research log

**Via browser:**
```
http://localhost:8000/logs
```

**Via SQLite CLI:**
```bash
sqlite3 logs/research_log.db "SELECT id, question, guardrail_triggered, evidence_sufficient FROM research_log LIMIT 5;"
```

**Export as JSON:**
```bash
python -c "from app import logging_store; logging_store.export_json('logs/sample_research_log.json')"
```

## Running tests

Verify the deterministic logic (guardrails, chunking, evidence gate) with no keys:

```bash
pytest -q
# Expected: 24 passed
```

## Troubleshooting

### `OPENAI_API_KEY is not set`
→ Check your `.env` file. The key must be `sk-...` format.

### `PINECONE_API_KEY is not set`
→ Check your `.env` file. The key must be `pcsk-...` format.

### `ValueError: index not found`
→ Run `python -m app.ingest` to create the index and upload vectors.

### `QueryResponse object has no attribute 'to_dict'`
→ This is a Pinecone SDK version issue. The code handles it automatically.

## File structure

```
app/
  ├── main.py              # FastAPI server
  ├── pipeline.py          # Core orchestration (5 steps)
  ├── ingest.py            # Embeddings + Pinecone + CLI
  ├── retrieval.py         # Vector search + evidence gate
  ├── guardrails.py        # Emergency detection
  ├── generation.py        # Grounded answer generation
  ├── logging_store.py     # SQLite research log
  ├── chunking.py          # Document splitting
  ├── config.py            # Settings from .env
  ├── schemas.py           # Pydantic models
  └── static/index.html    # Chat UI

data/
  ├── doc_1_hfpef_overview.md
  ├── doc_2_ckm_syndrome.md
  ├── doc_3_hfpef_treatments.md
  ├── doc_4_patient_self_care.md
  └── doc_5_safety_warnings.md

logs/
  └── sample_research_log.json   # Sample output

tests/
  └── 24 unit tests (no keys needed)

requirements.txt
.env.example
README.md (this)
SETUP.md (this)
```

## Next steps

1. Follow the **Setup** section above to get running
2. Read the **README.md** for architecture details
3. Run test cases to generate real outputs
4. Submit the repository (GitHub link or zip)
