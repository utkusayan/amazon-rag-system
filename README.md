# Amazon RAG Chatbot

AI-powered product recommendation system using Retrieval-Augmented Generation (RAG).

Graduation Thesis Project | Weaviate + OpenAI + Python | Updated April 2026

---

## Table of Contents

1. [Quick Start](#quick-start)
2. [Project Structure](#project-structure)
3. [Key Features](#key-features)
4. [Query Types](#query-types)
5. [Example Queries](#example-queries)
6. [Testing](#testing)
7. [Configuration](#configuration)
8. [Documentation](#documentation)
9. [Data Schema](#data-schema)
10. [Tech Stack](#tech-stack)
11. [Benchmark Results](#benchmark-results)

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set OpenAI API key
echo "OPENAI_API_KEY=sk-your-key" > .env

# 3. Start Weaviate
docker-compose up -d

# 4. Load data
python scripts/setup/filter_data.py
python scripts/setup/setup_weaviate.py
python scripts/setup/load_products_only.py
python scripts/setup/load_reviews_fast.py

# 5. Run chatbot
python scripts/chatbot.py
```

### System Requirements

| Component | Requirement |
|-----------|-------------|
| Python | 3.11+ |
| Docker | For Weaviate |
| RAM | 8GB minimum |
| OpenAI API | Valid API key |

---

## Project Structure

```
amazon-rag-system/
|-- config/config.py              # All configuration settings
|-- data/                         # Data files (50K products, 9M+ reviews)
|   |-- archive_v1/               # Archived V1 benchmark results
|   |-- charts_v2/                # Visualization outputs
|-- docs/                         # Documentation (9 guides)
|-- notebooks/                    # Jupyter notebooks
|-- scripts/
|   |-- chatbot.py                # Main entry point
|   |-- thesis_e2e_benchmark.py   # Benchmark evaluation
|   |-- thesis_visualizations.py  # Chart generation
|   |-- setup/                    # Data loading scripts
|   +-- utils/                    # Verification tools
|-- src/
|   |-- rag/                      # Core RAG pipeline
|   |   |-- query_router.py       # Hybrid query classification
|   |   |-- product_search.py     # BM25/Vector/RRF search + cross-encoder reranking
|   |   |-- review_retriever.py   # Review retrieval + composite scoring
|   |   |-- reranker.py           # Cross-encoder reranking (Phase 2)
|   |   |-- evidence_compressor.py# Evidence dedup + compression (Phase 2)
|   |   |-- context_generator.py  # LLM context builder
|   |   |-- rag_system.py         # Main orchestrator
|   |   +-- handlers/             # Query type handlers
|   |-- llm/                      # OpenAI integration + structured output
|   |-- weaviate_setup/           # Database setup
|   |-- utils/                    # Cache, validation, logging, latency tracking
|   +-- exceptions.py             # Custom exceptions
|-- tests/
|   |-- unit/                     # Unit tests (97 tests)
|   +-- integration/              # Integration tests
|-- docker-compose.yml
|-- pyproject.toml
+-- requirements.txt
```

---

## Key Features

| Feature | Description |
|---------|-------------|
| RRF Hybrid Search | Combines BM25 keyword + Vector semantic search |
| Cross-Encoder Reranking | Post-RRF reranking with `ms-marco-MiniLM-L-6-v2` (Phase 2) |
| Evidence Compression | Jaccard dedup, contradiction detection, token budgeting (Phase 2) |
| Composite Review Scoring | Helpfulness + recency + relevance + verified scoring (Phase 2) |
| Structured Output | JSON-formatted LLM responses with confidence & evidence (Phase 2) |
| No-Answer Policy | Declines when evidence is insufficient (Phase 2) |
| Latency Tracking | Per-stage pipeline instrumentation (Phase 2) |
| 14 Query Types | Hybrid classification with 97.8% accuracy |
| 28 FAQ Categories | Returns, shipping, tracking, payments, sizing, etc. |
| LLM: gpt-4o-mini | Best price/performance ($0.15/1M input tokens) |
| 50K Products | Amazon Clothing, Shoes and Jewelry dataset |
| 9M+ Reviews | Comprehensive review database for experience queries |
| Robustness | Handles typos, slang, and informal language |

---

## Query Types

The system classifies queries into 14 distinct types:

| Type | Description | Example |
|------|-------------|---------|
| greeting | Welcome messages | "Hello", "Hi there" |
| thanks | Gratitude responses | "Thank you", "Thanks" |
| faq | Policy questions (28 categories) | "What is your return policy?" |
| product_search | Find products by criteria | "Show me running shoes under $50" |
| product_info | Details about specific product | "Tell me about this jacket" |
| experience | Reviews and user opinions | "Is this comfortable?" |
| comparison | Compare products/brands | "Nike vs Adidas" |
| availability | Stock and size questions | "Is this in stock?" |
| recommendation | Personalized suggestions | "What do you recommend?" |
| creative | Outfit/styling ideas | "Create a beach outfit" |
| brand_query | Brand-specific searches | "Show me Nike products" |
| price_query | Price-focused searches | "What's the cheapest option?" |
| general | Catch-all category | Other queries |

---

## Example Queries

```
User: Find comfortable running shoes under $80
User: What's your return policy?
User: Compare Nike vs Adidas sneakers
User: Is this dress good for summer?
User: Create a beach party outfit
User: Do you have this in size 10?
User: What do customers say about durability?
```

---

## Testing

```bash
# Run all unit tests
pytest tests/unit/ -v

# Run with coverage
pytest tests/unit/ --cov=src --cov-report=term-missing

# Run specific test file
pytest tests/unit/test_query_router.py -v
```

Test Results: 97/97 unit tests passing (including 36 Phase 2 upgrade tests)

---

## Configuration

All settings in `config/config.py`:

```python
# Search method (with cross-encoder reranking)
SEARCH_CONFIG = {
    'search_method': 'rrf',
    'rrf_k': 60,
    'rerank_enabled': True,
    'rerank_model': 'cross-encoder/ms-marco-MiniLM-L-6-v2',
    'rerank_candidates': 20,
}

# Evidence compression
EVIDENCE_CONFIG = {
    'compression_enabled': True,
    'similarity_threshold': 0.55,
    'max_context_tokens': 400,
}

# Structured output & no-answer policy
GENERATION_CONFIG = {
    'structured_output_enabled': True,
    'no_answer_policy_enabled': True,
    'min_evidence_count': 2,
}

# LLM (gpt-4o-mini - best cost/quality)
LLM_CONFIG = {
    'model': 'gpt-4o-mini',
    'temperature': 0.7,
    'max_tokens': 500,
}

# Weaviate
WEAVIATE_CONFIG = {
    'host': 'localhost',
    'port': 8079,
}
```

---

## Documentation

See [docs/](./docs/) for detailed guides:

| Document | Description |
|----------|-------------|
| [ARCHITECTURE.md](./docs/ARCHITECTURE.md) | System diagrams and data flow |
| [LLM_INTEGRATION_GUIDE.md](./docs/LLM_INTEGRATION_GUIDE.md) | OpenAI setup and configuration |
| [SEARCH_METHODS.md](./docs/SEARCH_METHODS.md) | BM25, Vector, RRF comparison |
| [FAQ_SYSTEM.md](./docs/FAQ_SYSTEM.md) | FAQ keywords and responses |
| [QUERY_FLOW.md](./docs/QUERY_FLOW.md) | Query processing pipeline |
| [RRF_IMPLEMENTATION.md](./docs/RRF_IMPLEMENTATION.md) | Hybrid search algorithm |
| [UTILS_MODULE.md](./docs/UTILS_MODULE.md) | Utility functions reference |
| [EXCEPTION_HANDLING.md](./docs/EXCEPTION_HANDLING.md) | Error handling patterns |
| [docs/README.md](./docs/README.md) | Documentation index |

---

## Data Schema

### AmazonProducts

| Field | Type | Description |
|-------|------|-------------|
| parent_asin | string | Product ID (primary key) |
| title | string | Product name (vectorized) |
| price | float | Price in USD |
| average_rating | float | 1-5 stars |
| rating_number | int | Number of ratings |
| features | string | Product features (vectorized) |
| description | string | Product description |
| store | string | Seller/brand name |
| categories | list | Product categories |
| main_category | string | Primary category |

### AmazonReviews

| Field | Type | Description |
|-------|------|-------------|
| parent_asin | string | Links to product |
| text | string | Review content (BM25 indexed) |
| title | string | Review title |
| rating | float | 1-5 stars |
| helpful_vote | int | Helpfulness votes |
| verified_purchase | bool | Verified flag |
| timestamp | int | Review timestamp |

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Database | Weaviate (vector + BM25) |
| LLM | OpenAI gpt-4o-mini |
| Embeddings | text-embedding-3-small |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 (Phase 2) |
| Language | Python 3.11 |
| Testing | pytest |
| Containerization | Docker |

---

## Benchmark Results

### V2 Benchmark (252 queries)

| Metric | Score |
|--------|-------|
| Classification Accuracy | 81% |
| Search Relevance (MRR) | 0.847 |
| Robustness (typos/slang) | 78% |

### Hybrid Classification Performance

| Method | Accuracy |
|--------|----------|
| Rule-based only | 65% |
| LLM-only | 92% |
| Hybrid (Rule + LLM) | 97.8% |

See [data/README.md](./data/README.md) for detailed benchmark analysis.

---

## License

Educational project for graduation thesis.

---

Last Updated: April 2026 (Phase 2 upgrade)
