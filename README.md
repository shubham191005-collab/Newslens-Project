# 📡 NewsLens — AI-Powered News Intelligence Platform

An end-to-end ML pipeline that ingests news articles, classifies them 
with zero-shot NLP, and serves personalised recommendations through a 
hybrid recommender system with XGBoost CTR reranking.

## Architecture

```
NewsAPI → PostgreSQL → BART classifier + RoBERTa sentiment
       → TF-IDF content recommender + SVD collaborative filter
       → XGBoost CTR reranker → FastAPI → React frontend
```

## Key Results

| Metric | Score | Baseline |
|--------|-------|----------|
| Topic classifier accuracy | 90% | 20% random |
| CTR model ROC-AUC | 0.778 | 0.5 random |
| CTR model F1 | 0.827 | — |
| Content similarity lift | 2.8× | random |

## Stack

**Backend:** Python, FastAPI, SQLAlchemy, PostgreSQL  
**ML:** HuggingFace Transformers (BART, RoBERTa), XGBoost, scikit-learn  
**Frontend:** React 19, Vite, Recharts  
**Observability:** Weights & Biases  
**Search:** Elasticsearch (BM25)

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Copy environment file and fill in your keys
cp .env.example .env

# 3. Create database tables
python run_once.py

# 4. Fetch articles
python pipeline/fetcher.py

# 5. Run ML classification (requires GPU for speed)
python ml/run_models.py

# 6. Simulate users + train CTR model
python pipeline/simulate_users.py
python ml/ctr_model.py

# 7. Start API
uvicorn api.main:app --reload --port 8000

# 8. Start frontend
cd frontend && npm install && npm run dev
```

## Project Structure

```
newslens/
├── api/              # FastAPI REST API
├── config/           # Environment settings
├── database/         # SQLAlchemy models + connection
├── ml/               # Classifier, sentiment, recommender, CTR model
├── pipeline/         # NewsAPI fetcher, user simulation
├── search/           # Elasticsearch integration
├── frontend/         # React + Vite dashboard
└── run_eval.py       # Full system evaluation
```