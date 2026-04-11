# Source Code (src/)

Core source code for the Amazon RAG Chatbot system.

## Structure

```
src/
|-- __init__.py              # Package exports
|-- exceptions.py            # Custom exceptions
|
|-- rag/                     # RAG Pipeline
|   |-- constants.py         # Shared constants and keywords
|   |-- query_router.py      # Hybrid query classification (14 types)
|   |-- query_router_llm.py  # LLM-based classification fallback
|   |-- product_search.py    # Product search (BM25/Vector/RRF + reranking)
|   |-- review_retriever.py  # Review retrieval (BM25) + composite scoring
|   |-- reranker.py          # Cross-encoder reranking (Phase 2)
|   |-- evidence_compressor.py # Evidence dedup & compression (Phase 2)
|   |-- context_generator.py # LLM context builder
|   |-- rag_system.py        # Main orchestrator
|   +-- handlers/            # Query type handlers
|       |-- faq_handler.py
|       |-- experience_handler.py
|       +-- comparison_handler.py
|
|-- llm/                     # LLM Integration
|   |-- llm_client.py        # OpenAI API client (gpt-4o-mini)
|   +-- prompt_templates.py  # Response prompts + structured output templates
|
|-- data_processing/         # Data Preparation
|   |-- filters.py           # Data filtering
|   |-- loaders.py           # Data loading
|   +-- statistics.py        # Dataset stats
|
|-- weaviate_setup/          # Database
|   |-- connection.py        # Weaviate connection
|   |-- schema.py            # Collection schemas
|   +-- loader.py            # Batch data loading
|
+-- utils/                   # Utilities
    |-- cache.py             # Search and LLM caching
    |-- validation.py        # Input validation
    |-- logging_config.py    # Logging setup
    +-- timing.py            # Latency tracking (Phase 2)
```

---

## Quick Start

```python
from src.rag import RAGSystemWithLLM
from src.weaviate_setup import connect_to_weaviate

# Connect and create RAG system
client = connect_to_weaviate()
rag = RAGSystemWithLLM(client)

# Process query
response = rag.process_query("Find comfortable running shoes under $80")
print(response['response'])
```

---

## Module Details

### rag/ - Core Pipeline

| Component | Description |
|-----------|-------------|
| QueryRouter | Hybrid classification (rule-based + LLM) for 14 query types |
| ProductSearch | Hybrid search with RRF fusion (BM25 + Vector) + cross-encoder reranking |
| ReviewRetriever | BM25 keyword search on reviews + composite quality scoring |
| Reranker | Cross-encoder reranking using `ms-marco-MiniLM-L-6-v2` (Phase 2) |
| EvidenceCompressor | Review deduplication, contradiction detection, token budgeting (Phase 2) |
| ContextGenerator | Builds token-limited context for LLM |
| RAGSystemWithLLM | Main orchestrator combining all components |

### Query Types (14 total)

| Type | Description |
|------|-------------|
| greeting | Welcome messages |
| thanks | Gratitude responses |
| faq | Policy questions (28 categories) |
| product_search | Find products by criteria |
| product_info | Details about specific product |
| experience | Reviews and user opinions |
| comparison | Compare products/brands |
| availability | Stock and size questions |
| recommendation | Personalized suggestions |
| creative | Outfit/styling ideas |
| brand_query | Brand-specific searches |
| price_query | Price-focused searches |
| general | Catch-all category |

### rag/handlers/ - Query Handlers

| Handler | Query Types |
|---------|-------------|
| FAQHandler | Return policy, shipping, tracking, payments (28 categories) |
| ExperienceHandler | Reviews, comfort, durability, sizing feedback |
| ComparisonHandler | Brand vs brand, product comparisons |

### llm/ - OpenAI Integration

| Feature | Details |
|---------|---------|
| Model | gpt-4o-mini (best cost/quality) |
| Accuracy | 97.8% hybrid classification |
| Features | Retry logic, token tracking, temperature control |
| Embeddings | text-embedding-3-small via Weaviate || Structured Output | JSON-formatted responses with confidence/evidence fields (Phase 2) |
### weaviate_setup/ - Database

| Collection | Indexing | Purpose |
|------------|----------|---------|
| AmazonProducts | BM25 + HNSW Vector | Product search (50K items) |
| AmazonReviews | BM25 only | Review retrieval (9M+ reviews) |

---

## Query Flow

```
User Query
    |
    v
QueryRouter (classify into 14 types)
    |
    v
+-------------------------------------------+
| greeting/thanks --> Static response       |
| faq --> FAQHandler (28 categories)        |
| experience --> ExperienceHandler          |
| comparison --> ComparisonHandler          |
| product_search --> ProductSearch + Reviews|
| recommendation --> Personalized results   |
| creative --> Outfit suggestions           |
+-------------------------------------------+
    |
    v
Cross-Encoder Reranking (Phase 2)
    |
    v
Review Scoring + Evidence Compression (Phase 2)
    |
    v
ContextGenerator (build prompt)
    |
    v
LLMClient (generate structured response)
    |
    v
No-Answer Policy Check (Phase 2)
    |
    v
Natural Language Response + Latency Metrics
```

---

## Design Decisions

1. Reviews not vectorized - BM25 only (saves embedding costs for 9M+ reviews)
2. RRF hybrid search - Combines keyword + semantic for better results
3. Cross-encoder reranking - Boosts precision on top-K candidates after RRF (Phase 2)
4. Composite review scoring - Weighs helpfulness, recency, relevance, verified status (Phase 2)
5. Evidence compression - Deduplicates near-identical reviews, detects contradictions (Phase 2)
6. Structured LLM output - JSON responses with confidence scores and evidence tracking (Phase 2)
7. No-answer policy - Declines gracefully when evidence is insufficient (Phase 2)
8. Latency instrumentation - Per-stage timing for pipeline optimization (Phase 2)
9. Hybrid classification - Rule-based (fast) + LLM fallback (accurate)
10. Handler pattern - Each query type has dedicated handler
11. Graceful fallback - Works without LLM (returns structured data)
