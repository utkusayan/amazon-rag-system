# Amazon RAG Chatbot - Documentation

**Retrieval-Augmented Generation system for e-commerce product recommendations.**

Built for graduation thesis | Updated April 2026 (Phase 2 upgrade)

---

## Table of Contents

1. [Documentation Index](#documentation-index)
2. [Quick Start](#quick-start)
3. [Test Results](#test-results)
4. [Project Structure](#project-structure)
5. [Key Features](#key-features)
6. [Configuration](#configuration)
7. [System Requirements](#system-requirements)

---

## Documentation Index

| Document | Description |
|----------|-------------|
| [ARCHITECTURE.md](ARCHITECTURE.md) | System architecture and flow diagrams |
| [PRESENTATION_SLIDES.md](PRESENTATION_SLIDES.md) | 16-slide presentation with speaker notes |
| [QUERY_FLOW.md](QUERY_FLOW.md) | Query processing pipeline (14 types) |
| [SEARCH_METHODS.md](SEARCH_METHODS.md) | BM25, Vector, RRF search + cross-encoder reranking |
| [FAQ_SYSTEM.md](FAQ_SYSTEM.md) | FAQ system (28 categories, 162+ keywords) |
| [LLM_INTEGRATION_GUIDE.md](LLM_INTEGRATION_GUIDE.md) | OpenAI setup and configuration |
| [RRF_IMPLEMENTATION.md](RRF_IMPLEMENTATION.md) | Hybrid search implementation |
| [EXCEPTION_HANDLING.md](EXCEPTION_HANDLING.md) | Error handling system |
| [UTILS_MODULE.md](UTILS_MODULE.md) | Validation, caching, and latency tracking utilities |

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set OpenAI API key
echo "OPENAI_API_KEY=sk-your-key" > .env

# 3. Start Weaviate
docker-compose up -d

# 4. Setup data
python scripts/setup/filter_data.py
python scripts/setup/setup_weaviate.py
python scripts/setup/load_products_only.py
python scripts/setup/load_reviews_fast.py

# 5. Run chatbot
python scripts/chatbot.py
```

---

## Test Results

| Test Suite | Passed | Total |
|------------|--------|-------|
| Unit Tests | 61 | 61 |
| Phase 2 Upgrades | 36 | 36 |
| FAQ System | 166 | 166 |
| Validation | 94 | 94 |
| Exceptions | 55 | 55 |
| **Total** | **412** | **412** |

### Running Tests

```bash
# Run all unit tests
pytest tests/unit/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/unit/test_query_router.py -v
```

### Benchmark Results

| Metric | Value |
|--------|-------|
| Query Classification Accuracy | 97.8% |
| Query Types Supported | 14 |
| Average Response Time | 2-3 seconds |
| Pattern Match Response | <10ms |
| Phase 2 Upgrade Tests | 36/36 |

---

## Project Structure

```
amazon-rag-system/
|
+-- config/
|   +-- config.py              # All configuration settings
|
+-- data/
|   +-- sampled_products.jsonl # 50K products
|   +-- sampled_reviews.jsonl  # Customer reviews
|   +-- benchmark_dataset.json # Test queries
|   +-- charts/                # Visualization outputs
|
+-- docs/                      # Documentation (you are here)
|
+-- notebooks/                 # Jupyter notebooks
|
+-- scripts/
|   +-- chatbot.py             # Main entry point
|   +-- thesis_e2e_benchmark.py
|   +-- setup/                 # Data loading scripts
|   +-- utils/                 # Verification tools
|
+-- src/
|   +-- rag/                   # Core RAG pipeline
|   |   +-- query_router.py
|   |   +-- query_router_llm.py
|   |   +-- product_search.py
|   |   +-- review_retriever.py
|   |   +-- reranker.py            # Cross-encoder reranking (Phase 2)
|   |   +-- evidence_compressor.py # Evidence compression (Phase 2)
|   |   +-- context_generator.py
|   |   +-- rag_system.py
|   |   +-- handlers/
|   |
|   +-- llm/                   # OpenAI integration
|   |   +-- llm_client.py
|   |   +-- prompt_templates.py
|   |
|   +-- weaviate_setup/        # Database setup
|   +-- utils/                 # Cache, validation, logging, latency tracking
|   +-- exceptions.py
|
+-- tests/
|   +-- unit/
|   +-- integration/
|
+-- docker-compose.yml
+-- pyproject.toml
+-- requirements.txt
```

---

## Key Features

| Feature | Description |
|---------|-------------|
| **RRF Hybrid Search** | Combines BM25 + Vector for optimal results |
| **Cross-Encoder Reranking** | Post-RRF reranking with ms-marco-MiniLM-L-6-v2 (Phase 2) |
| **Evidence Compression** | Jaccard dedup, contradiction detection, token budgeting (Phase 2) |
| **Composite Review Scoring** | Helpfulness + recency + relevance + verified weighting (Phase 2) |
| **Structured LLM Output** | JSON responses with confidence & evidence fields (Phase 2) |
| **No-Answer Policy** | Declines gracefully when evidence is insufficient (Phase 2) |
| **Latency Tracking** | Per-stage pipeline instrumentation (Phase 2) |
| **14 Query Types** | Greeting, FAQ, Product, Experience, Comparison, etc. |
| **97.8% Classification** | Hybrid pattern matching + LLM classification |
| **28 FAQ Categories** | Returns, shipping, tracking, payments, sizing, etc. |
| **Multi-Intent Detection** | Handle "Hi! Show me shoes" as greeting + product search |
| **Context-Aware Follow-ups** | Resolve "Any in red?" based on conversation history |
| **LLM: GPT-4o-mini** | Best price/performance ($0.15/1M input tokens) |
| **50K Products** | Clothing, Shoes and Jewelry dataset |

### Query Types Supported

| Type | Description |
|------|-------------|
| greeting | Hello, hi, hey, howdy |
| farewell | Bye, goodbye, see you |
| thanks | Thank you, thanks |
| product_search | Find me, show me products |
| product_details | Tell me about specific product |
| experience | How comfortable? How's the fit? |
| comparison | Nike vs Adidas, compare products |
| recommendation | What shoes for hiking? |
| availability | Is this in size 10? |
| price | How much does this cost? |
| recency | Newest arrivals, latest products |
| review_quality | How many 5-star reviews? |
| faq | Return policy, shipping questions |

---

## Configuration

### Main Configuration File

```python
# config/config.py

SEARCH_CONFIG = {
    'search_method': 'rrf',
    'rrf_k': 60,
    'max_results': 10,
    'rerank_enabled': True,
    'rerank_model': 'cross-encoder/ms-marco-MiniLM-L-6-v2',
    'rerank_candidates': 20,
}

EVIDENCE_CONFIG = {
    'compression_enabled': True,
    'similarity_threshold': 0.55,
    'max_context_tokens': 400,
    'max_review_chars': 250,
}

GENERATION_CONFIG = {
    'structured_output_enabled': True,
    'no_answer_policy_enabled': True,
    'min_evidence_count': 2,
    'low_confidence_threshold': 0.3,
}

LLM_CONFIG = {
    'model': 'gpt-4o-mini',
    'temperature': 0.7,
    'max_tokens': 500,
    'timeout': 30,
}

WEAVIATE_CONFIG = {
    'host': 'localhost',
    'port': 8079,
}

CLASSIFICATION_CONFIG = {
    'use_llm': True,
    'confidence_threshold': 0.7,
    'fallback_to_heuristics': True,
}
```

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `OPENAI_API_KEY` | OpenAI API key | Yes |
| `LLM_MODEL` | Model override | No |
| `WEAVIATE_HOST` | Weaviate host | No |
| `WEAVIATE_PORT` | Weaviate port | No |

---

## System Requirements

| Requirement | Minimum | Recommended |
|-------------|---------|-------------|
| Python | 3.10+ | 3.11+ |
| RAM | 4GB | 8GB |
| Docker | 20.10+ | Latest |
| Disk Space | 2GB | 5GB |

### Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| weaviate-client | 3.x | Vector database |
| openai | 1.x | LLM integration |
| sentence-transformers | 2.2+ | Cross-encoder reranking (Phase 2) |
| fastapi | 0.100+ | REST API (Phase 2) |
| pydantic | 2.0+ | Data validation (Phase 2) |
| python-dotenv | 1.x | Environment management |
| pytest | 7.x | Testing framework |

---

**Document Version:** 3.0  
**Last Updated:** April 2026 (Phase 2 upgrade)  
**Query Classification Accuracy:** 97.8%
