# Semantic Search Engine — AI/ML Knowledge Base

> Vector-based semantic search over 30 AI/ML documents using TF-IDF embeddings, bigrams, and cosine similarity ranking.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF-F7931E?logo=scikit-learn)
![Plotly](https://img.shields.io/badge/Plotly-4%20Charts-3F4F75?logo=plotly)
![Docs](https://img.shields.io/badge/Knowledge%20Base-30%20docs-brightgreen)

---

## Architecture

```
User Query
    │
    ▼
TF-IDF Vectorization (sublinear, bigrams)
    │
    ▼
Cosine Similarity vs. Index (30 × 1,982 matrix)
    │
    ▼
Ranked Results (score + snippet + category)
    │
    ├── Optional: Category Filter
    └── Top-K Results → JSON
```

---

## Test Results (7 Queries)

| Query | Top Result | Score |
|---|---|---|
| How do neural networks learn? | Introduction to Neural Networks | 0.275 |
| RAG and vector databases for LLMs | Vector Databases | 0.305 |
| time series forecasting LSTM | Time Series Analysis | 0.300 |
| jobs salary AI engineer Germany | German AI Job Market 2026 | 0.182 |
| deploy ML Docker Kubernetes *(MLOps filter)* | Kubernetes for ML Workloads | 0.260 |
| fine-tuning transformers Hugging Face | Transfer Learning | 0.325 |
| SQL data warehouse analytics | SQL and Data Warehousing | 0.264 |

---

## Knowledge Base (30 documents, 9 categories)

| Category | Docs |
|---|---|
| Deep Learning | 7 |
| NLP | 7 |
| Classical ML | 5 |
| Tools | 4 |
| MLOps | 4 |
| ML Theory | 4 |
| Infrastructure | 1 |
| Data Engineering | 1 |
| Career | 1 |

---

## Visualizations

| File | Description |
|---|---|
| `chart1_corpus_overview.html` | Documents per category |
| `chart2_retrieval_scores.html` | Top-1 score per query |
| `chart3_similarity_heatmap.html` | Query × Document similarity matrix |
| `chart4_top_terms.html` | Top 20 terms by TF-IDF weight |

---

## Getting Started

```bash
git clone https://github.com/Razafindriatsara/semantic-search-engine
cd semantic-search-engine
pip install scikit-learn pandas plotly
jupyter notebook semantic_search_engine.ipynb
```

---

## Production Extensions

- Replace TF-IDF with **sentence-transformers** (`all-MiniLM-L6-v2`) for true semantic embeddings
- Use **ChromaDB** or **Pinecone** as scalable vector store
- Add **BM25 hybrid search** (keyword + semantic) for better recall
- Build **FastAPI endpoint** `/search?q=...` (→ Project 5)
- Add **query expansion** using an LLM to rephrase queries
- Connect to **RAG pipeline** for answer generation (→ Project 3)
