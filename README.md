# SenseML

**An interactive 2D/3D Machine Learning learning lab and automated AutoML studio.**

Upload any CSV or Excel dataset to diagnose data health, visually explore **20 ML algorithms** with live mathematical proofs, or benchmark models with **5-fold cross-validation** and export production-ready pipelines.

**Live Demo:** https://sense-ml.onrender.com

---

## Why SenseML?

Most ML tools act as black boxes that output predictions without explaining *why* a model works or *why* another fails. SenseML turns any raw dataset into a transparent, hands-on workspace where beginners build real intuition and developers ship reliable baselines fast.

---

## Key Features

### 1. Dataset Diagnostics & Smart Setup
- **CSV / Excel Upload** (`.csv`, `.xlsx`, `.xls`) plus 3 built-in demo datasets (`telco_churn`, `credit_risk`, `housing_idx`).
- **Data Health Score (0–100):** Instant scan with a **View Detail** report covering missing values, duplicates, ID-like/constant columns, and feature correlation strength.
- **Task & Target Inference:** Auto-detects **Classification**, **Regression**, or **Clustering** with manual override and interactive input feature toggles.

### 2. Learning Mode (2D / 3D Visual Lab)
- **Progressive 3-Stage Flow:** Ranked problem-type overview cards → category algorithm cards with dataset-specific *"Why it fits"* explanations → interactive Detail Lab.
- **20 Algorithms:** 9 Classification, 8 Regression, and 3 Clustering algorithms with **#1 GOLD / #2 SILVER / #3 BRONZE** ranking badges, live search, and sorting.
- **2D & 3D Interactive Canvases:** Toggle between **2D Lab** and **3D View** with algorithm-specific architecture diagrams, hyperparameter sliders, click-to-test points, outlier dragging, and step-by-step clustering.
- **Live Math Proof:** Plain-English formula explanation with actual dataset row values plugged in (`Try Random Row`) and a clean 4-step breakdown.
- **Side-by-Side Comparison:** Compare any two peer algorithms with dual plots and a plain-English winner verdict.

### 3. Professional AutoML Mode
- **5-Fold Cross-Validation:** Non-blocking background training across Scikit-learn, XGBoost, and LightGBM with a sortable leaderboard and model rationale.
- **Batch Predictions & Exports:** Upload unseen files for batch inference (`.csv`), download serialized `ColumnTransformer` + model bundles (`.pkl`), or export standalone PEP-8 Python scripts (`.py`).

### 4. Built-in AI Learning Tutor
- **BYOK Multi-Provider Support:** Bring your own API key (Auto-Detect, Google Gemini, OpenAI, Anthropic Claude, Groq, OpenRouter, or custom OpenAI-compatible base URL).
- **Optional Free Groq Fallback:** Supports a server-side `GROQ_API_KEY` with per-IP daily rate limiting (`15 req/day` default) and a strict ML-only tutor prompt.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend** | Python 3.11+, FastAPI, Pydantic v2, SQLAlchemy (async), Loguru |
| **ML & Data** | Scikit-learn, XGBoost, LightGBM, Pandas, NumPy, Joblib |
| **Database** | SQLite (`aiosqlite`) by default · PostgreSQL (`asyncpg`) supported |
| **Auth & Security** | JWT (`HS256`), `bcrypt` password hashing, IP-based AI tutor rate limiting |
| **Frontend** | HTML5 Canvas (2D/3D), Vanilla JavaScript, Tailwind CSS (Light Blue Edition: Ice / Powder / Aqua Mist) |
| **DevOps & Tests** | Docker, Docker Compose, Render (`render.yaml`), GitHub Actions CI, Pytest |

---

## Project Structure

```text
Sense-ML/
├── api/
│   ├── main.py              # FastAPI app factory, CORS, middleware & static UI mount
│   ├── dependencies.py      # DB session & JWT/workspace user dependencies
│   ├── exceptions.py        # Custom error handlers
│   ├── routers/             # auth, datasets, analysis, training, predictions, exports
│   └── schemas/             # Pydantic request/response contracts
├── core/                    # 10 modular ML engines (profiler, quality, task_inference,
│                            # target_recommender, feature_analyzer, preprocessing_planner,
│                            # model_recommender, training_engine, explainability, learning_engine)
├── db/
│   ├── database.py          # Async SQLAlchemy engine & session factory
│   ├── models.py            # 5-table schema: User, Dataset, TrainingJob, TrainedModel, Prediction
│   └── repositories/        # Repository pattern (user, dataset, training)
├── services/                # upload, analysis, auth, training, pipeline, code export, download
├── tasks/                   # Background training worker (pending → running → completed | failed)
├── frontend/
│   ├── index.html           # Light Blue Edition single-page UI
│   └── app.js               # 2D/3D canvas rendering, custom dropdowns & API controller
├── tests/                   # 25 pytest integration tests
├── Dockerfile
├── docker-compose.yml       # FastAPI + PostgreSQL 15 with healthchecks
└── render.yaml              # Render free-tier blueprint config
```

---

## Quick Start

### Option 1: Run Locally (Python)

```bash
git clone https://github.com/Preethis-23/sense-ML.git
cd sense-ML

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
uvicorn api.main:app --reload --port 8001
```

Open **http://127.0.0.1:8001/** in your browser.
API docs (Swagger UI): **http://127.0.0.1:8001/docs**

### Option 2: Run with Docker Compose (FastAPI + PostgreSQL)

```bash
docker compose up --build
```

Open **http://localhost:8000/**.

---

## Environment Variables

Copy `.env.example` to `.env` to customize settings (all optional for local SQLite runs):

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `DATABASE_URL` | `sqlite+aiosqlite:///./senseml.db` | Async SQLAlchemy connection string (set to PostgreSQL in production) |
| `SECRET_KEY` | dev placeholder | JWT signing secret (override in production) |
| `GROQ_API_KEY` | *(empty)* | Optional server-side Groq key for free IP-limited AI Tutor usage |
| `TUTOR_FREE_DAILY_LIMIT` | `15` | Max free AI Tutor questions per IP per day |

---

## Testing & Deployment

Run the integration test suite:

```bash
pytest -v
```

- **Tests:** 25/25 passing across auth, datasets, analysis, 20-algorithm compatibility, AutoML training, predictions, and exports.
- **Health Endpoint:** `GET /health` returns `{"status": "healthy"}`.
- **Render Deployment:** Configured via `render.yaml` (`plan: free`). The frontend is served directly at `/` (and also mounted at `/workspace`).
