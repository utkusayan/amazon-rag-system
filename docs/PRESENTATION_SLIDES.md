# Hybrid Search-Augmented RAG System - Graduation Thesis Presentation

## Final Project Presentation

---

## Slide 1: Title

```
╔════════════════════════════════════════════════════════════════════════════╗
║                                                                             ║
║        HYBRID SEARCH-AUGMENTED RAG-BASED PRODUCT DISCOVERY                  ║
║              AND QUESTION ANSWERING SYSTEM                                  ║
║                                                                             ║
║          Intelligent E-Commerce Assistant using                             ║
║          BM25 + Vector Search with LLM Generation                           ║
║                                                                             ║
║     ─────────────────────────────────────────────────────────────          ║
║                                                                             ║
║                                                                             ║
║     Student: [Your Name]                                                    ║
║     Advisor: [Advisor Name]                                                 ║
║     Course: Graduation Thesis                                               ║
║     Date: January 2026                                                      ║
║                                                                             ║
║                                                                             ║
║     Tech Stack: Python 3.11 │ Weaviate │ OpenAI GPT-4o-mini │ Docker        ║
║                                                                             ║
║                                                                             ║
╚════════════════════════════════════════════════════════════════════════════╝
```

---

## Slide 2: Problem Statement

```
╔════════════════════════════════════════════════════════════════════════════╗
║  PROBLEM STATEMENT                                                          ║
╠════════════════════════════════════════════════════════════════════════════╣
║                                                                             ║
║  Traditional E-Commerce Search Limitations:                                 ║
║                                                                             ║
║  ❌ Keyword-only search misses semantic meaning                             ║
║     "comfy shoes" ≠ "comfortable footwear"                                  ║
║                                                                             ║
║  ❌ No understanding of customer experiences                                ║
║     Can't answer: "Is this product durable?"                                ║
║                                                                             ║
║  ❌ Rigid, template-based responses                                         ║
║     No natural conversation flow                                            ║
║                                                                             ║
║  ❌ No context awareness                                                    ║
║     Follow-up questions fail: "What about Nike?"                            ║
║                                                                             ║
║  ─────────────────────────────────────────────────────────────────────────  ║
║                                                                             ║
║  SOLUTION: RAG-based chatbot combining:                                     ║
║                                                                             ║
║  ✅ Hybrid search (BM25 + Vector + RRF fusion)                              ║
║  ✅ Customer review analysis from 9M+ reviews                               ║
║  ✅ LLM-powered natural responses (GPT-4o-mini)                             ║
║  ✅ 13 query types with hybrid classification                               ║
║  ✅ 28 FAQ categories for policy questions                                  ║
║                                                                             ║
╚════════════════════════════════════════════════════════════════════════════╝
```

---

## Slide 3: What is RAG?

```
╔════════════════════════════════════════════════════════════════════════════╗
║  RETRIEVAL-AUGMENTED GENERATION (RAG)                                       ║
╠════════════════════════════════════════════════════════════════════════════╣
║                                                                             ║
║  RAG = Retrieval + Generation                                               ║
║                                                                             ║
║  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                  ║
║  │   USER       │    │   RETRIEVE   │    │   GENERATE   │                  ║
║  │   QUERY      │ ─► │   RELEVANT   │ ─► │   RESPONSE   │                  ║
║  │              │    │   DATA       │    │   WITH LLM   │                  ║
║  └──────────────┘    └──────────────┘    └──────────────┘                  ║
║                                                                             ║
║  ─────────────────────────────────────────────────────────────────────────  ║
║                                                                             ║
║  WHY RAG?                                                                   ║
║                                                                             ║
║  ┌────────────────┬────────────────────────────────────────────────────┐   ║
║  │ Approach       │ Problem                                            │   ║
║  ├────────────────┼────────────────────────────────────────────────────┤   ║
║  │ LLM alone      │ Hallucinations, outdated information               │   ║
║  │ Database alone │ No natural language understanding                  │   ║
║  │ RAG            │ ✅ Accurate, grounded, conversational              │   ║
║  └────────────────┴────────────────────────────────────────────────────┘   ║
║                                                                             ║
╚════════════════════════════════════════════════════════════════════════════╝
```

---

## Slide 4: System Architecture

```
╔════════════════════════════════════════════════════════════════════════════╗
║  SYSTEM ARCHITECTURE                                                        ║
╠════════════════════════════════════════════════════════════════════════════╣
║                                                                             ║
║                   ┌─────────────────────────────────┐                       ║
║                   │     User Interface (CLI)         │                       ║
║                   └───────────────┬─────────────────┘                       ║
║                                   ▼                                         ║
║                   ┌─────────────────────────────────┐                       ║
║                   │   Hybrid Query Router            │                       ║
║                   │  • 13 query types detection      │                       ║
║                   │  • Rule-based + LLM fallback     │                       ║
║                   │  • 81% accuracy on hard cases    │                       ║
║                   └───────────────┬─────────────────┘                       ║
║                                   ▼                                         ║
║                   ┌─────────────────────────────────┐                       ║
║                   │      RAG Orchestrator            │                       ║
║                   │  • Query type handlers           │                       ║
║                   │  • Context management            │                       ║
║                   └───────────────┬─────────────────┘                       ║
║          ┌────────────────────────┼────────────────────────┐                ║
║          ▼                        ▼                        ▼                ║
║   ┌─────────────┐        ┌─────────────┐        ┌─────────────┐            ║
║   │  Product    │        │   Review    │        │  Context    │            ║
║   │  Search     │        │  Retriever  │        │  Generator  │            ║
║   │  (RRF)      │        │  (BM25)     │        │  (LLM)      │            ║
║   └──────┬──────┘        └──────┬──────┘        └──────┬──────┘            ║
║          └───────────────────────┼───────────────────────┘                  ║
║                                  ▼                                          ║
║                   ┌─────────────────────────────────┐                       ║
║                   │    Weaviate Vector Database      │                       ║
║                   │  • 50K products (vectorized)     │                       ║
║                   │  • 9M+ reviews (BM25 only)       │                       ║
║                   └───────────────┬─────────────────┘                       ║
║                                   ▼                                         ║
║                   ┌─────────────────────────────────┐                       ║
║                   │    OpenAI GPT-4o-mini            │                       ║
║                   │  • Classification fallback       │                       ║
║                   │  • Response generation           │                       ║
║                   └─────────────────────────────────┘                       ║
║                                                                             ║
╚════════════════════════════════════════════════════════════════════════════╝
```

---

## Slide 5: Search Methods (Key Innovation)

```
╔════════════════════════════════════════════════════════════════════════════╗
║  HYBRID SEARCH: BM25 + VECTOR + RRF                                         ║
╠════════════════════════════════════════════════════════════════════════════╣
║                                                                             ║
║  ┌─────────────────────────────────────────────────────────────────────┐   ║
║  │                    USER QUERY                                        │   ║
║  │              "comfortable running shoes"                             │   ║
║  └────────────────────────┬────────────────────────────────────────────┘   ║
║                           │                                                 ║
║           ┌───────────────┴───────────────┐                                 ║
║           ▼                               ▼                                 ║
║  ┌─────────────────┐            ┌─────────────────┐                        ║
║  │     BM25        │            │     VECTOR      │                        ║
║  │  Keyword Match  │            │ Semantic Search │                        ║
║  ├─────────────────┤            ├─────────────────┤                        ║
║  │ "running shoes" │            │ "comfortable    │                        ║
║  │ exact matches   │            │  footwear for   │                        ║
║  │                 │            │  exercise"      │                        ║
║  └────────┬────────┘            └────────┬────────┘                        ║
║           │                               │                                 ║
║           └───────────────┬───────────────┘                                 ║
║                           ▼                                                 ║
║  ┌─────────────────────────────────────────────────────────────────────┐   ║
║  │              RRF (Reciprocal Rank Fusion)                            │   ║
║  │                                                                      │   ║
║  │                         1                                            │   ║
║  │         Score(d) = Σ  ─────────                                      │   ║
║  │                      k + rank                                        │   ║
║  │                                                                      │   ║
║  │  Combines rankings from both methods for best results                │   ║
║  └─────────────────────────────────────────────────────────────────────┘   ║
║                                                                             ║
╚════════════════════════════════════════════════════════════════════════════╝
```

---

## Slide 6: Query Types

```
╔════════════════════════════════════════════════════════════════════════════╗
║  INTELLIGENT QUERY ROUTING (HYBRID CLASSIFICATION)                          ║
╠════════════════════════════════════════════════════════════════════════════╣
║                                                                             ║
║  The system detects 13 different query types using hybrid approach:         ║
║                                                                             ║
║  ┌─────────────┬───────────────────────────┬────────────────────────────┐  ║
║  │ Query Type  │ Example                   │ Handling                   │  ║
║  ├─────────────┼───────────────────────────┼────────────────────────────┤  ║
║  │ greeting    │ "Hi there!"               │ Static friendly response   │  ║
║  │ thanks      │ "Thank you"               │ Acknowledgment response    │  ║
║  │ goodbye     │ "Bye!"                    │ Farewell message           │  ║
║  │ chitchat    │ "How are you?"            │ Conversational handler     │  ║
║  │ faq         │ "Return policy?"          │ 28 FAQ categories + LLM    │  ║
║  │ product     │ "Blue running shoes"      │ RRF Hybrid Search          │  ║
║  │ experience  │ "Is it comfortable?"      │ Review-first BM25 search   │  ║
║  │ comparison  │ "Nike vs Adidas"          │ Multi-product comparison   │  ║
║  │ creative    │ "Summer outfit ideas"     │ Creative prompt templates  │  ║
║  │ follow_up   │ "What about Nike?"        │ Context resolution         │  ║
║  │ recency     │ "Latest reviews"          │ Time-based filtering       │  ║
║  │ review_qlt  │ "Best rated shoes?"       │ Rating-based filtering     │  ║
║  │ ambiguous   │ "hmm"                     │ Clarification request      │  ║
║  └─────────────┴───────────────────────────┴────────────────────────────┘  ║
║                                                                             ║
║  HYBRID CLASSIFICATION APPROACH:                                            ║
║  ┌──────────────────────────────────────────────────────────────────────┐  ║
║  │  1. Fast rule-based patterns (1.5ms avg) → handles 80% of queries    │  ║
║  │  2. LLM fallback for complex/ambiguous cases (357ms avg)             │  ║
║  │  3. Combined: 81% accuracy on challenging test set                   │  ║
║  └──────────────────────────────────────────────────────────────────────┘  ║
║                                                                             ║
╚════════════════════════════════════════════════════════════════════════════╝
```

---

## Slide 7: Experience Query Flow (Review-First)

```
╔════════════════════════════════════════════════════════════════════════════╗
║  EXPERIENCE QUERY: REVIEW-FIRST FLOW                                        ║
╠════════════════════════════════════════════════════════════════════════════╣
║                                                                             ║
║  Query: "Are these shoes comfortable for walking?"                          ║
║                                                                             ║
║  ┌─────────────────────────────────────────────────────────────────────┐   ║
║  │ STEP 1: Detect aspect = "comfort"                                    │   ║
║  └────────────────────────┬────────────────────────────────────────────┘   ║
║                           ▼                                                 ║
║  ┌─────────────────────────────────────────────────────────────────────┐   ║
║  │ STEP 2: BM25 search reviews for comfort keywords                     │   ║
║  │         "comfortable", "comfy", "cushion", "support"                 │   ║
║  └────────────────────────┬────────────────────────────────────────────┘   ║
║                           ▼                                                 ║
║  ┌─────────────────────────────────────────────────────────────────────┐   ║
║  │ STEP 3: Extract unique product ASINs from reviews                    │   ║
║  └────────────────────────┬────────────────────────────────────────────┘   ║
║                           ▼                                                 ║
║  ┌─────────────────────────────────────────────────────────────────────┐   ║
║  │ STEP 4: Fetch product details by ASINs                               │   ║
║  └────────────────────────┬────────────────────────────────────────────┘   ║
║                           ▼                                                 ║
║  ┌─────────────────────────────────────────────────────────────────────┐   ║
║  │ STEP 5: LLM summarizes customer experiences                          │   ║
║  │         "Based on 15 reviews, customers find..."                     │   ║
║  └─────────────────────────────────────────────────────────────────────┘   ║
║                                                                             ║
║  KEY INSIGHT: Reviews searched FIRST, then products fetched                 ║
║                                                                             ║
╚════════════════════════════════════════════════════════════════════════════╝
```

---

## Slide 8: Database Schema

```
╔════════════════════════════════════════════════════════════════════════════╗
║  WEAVIATE DATABASE SCHEMA                                                   ║
╠════════════════════════════════════════════════════════════════════════════╣
║                                                                             ║
║  ┌───────────────────────────────────────────────────────────────────┐     ║
║  │                 AmazonProducts (~50,000)                           │     ║
║  │                 ══════════════════════                             │     ║
║  │  • parent_asin (ID)      • title (vectorized)                     │     ║
║  │  • price                 • average_rating                         │     ║
║  │  • features (vectorized) • description (vectorized)               │     ║
║  │  • store                 • categories                             │     ║
║  │                                                                    │     ║
║  │  Vectorizer: OpenAI text-embedding-3-small                         │     ║
║  │  Index: HNSW (vector) + BM25 (keyword)                             │     ║
║  └───────────────────────────────────────────────────────────────────┘     ║
║                              │                                              ║
║                              │ parent_asin (foreign key)                    ║
║                              ▼                                              ║
║  ┌───────────────────────────────────────────────────────────────────┐     ║
║  │                 AmazonReviews (~9M+)                                │     ║
║  │                 ═══════════════════                                 │     ║
║  │  • parent_asin           • rating        • text                   │     ║
║  │  • verified_purchase     • helpful_vote  • timestamp              │     ║
║  │  • title                                                          │     ║
║  │                                                                    │     ║
║  │  Vectorizer: NONE (BM25 only - significant cost savings!)          │     ║
║  │  Index: BM25 keyword search only                                   │     ║
║  └───────────────────────────────────────────────────────────────────┘     ║
║                                                                             ║
║  💡 Design Decision: Reviews use BM25-only to avoid embedding costs         ║
║     while maintaining effective keyword-based experience queries            ║
║                                                                             ║
╚════════════════════════════════════════════════════════════════════════════╝
```

---

## Slide 9: LLM Integration

```
╔════════════════════════════════════════════════════════════════════════════╗
║  LLM INTEGRATION (GPT-4o-mini)                                              ║
╠════════════════════════════════════════════════════════════════════════════╣
║                                                                             ║
║  WHY GPT-4o-mini?                                                           ║
║  ┌──────────────────────────────────────────────────────────────────────┐  ║
║  │  • Best price/performance: $0.15/1M input tokens                     │  ║
║  │  • Fast response time: ~357ms for classification                     │  ║
║  │  • High quality outputs for e-commerce domain                        │  ║
║  └──────────────────────────────────────────────────────────────────────┘  ║
║                                                                             ║
║  LLM USED FOR TWO PURPOSES:                                                 ║
║                                                                             ║
║  1. QUERY CLASSIFICATION (Fallback)                                         ║
║     • Handles ambiguous queries that rule-based system can't classify       ║
║     • JSON output: {query_type, confidence, parameters}                     ║
║     • 80% accuracy on challenging test cases                                ║
║                                                                             ║
║  2. RESPONSE GENERATION                                                     ║
║  ┌────────────────┬─────────────────────────┬────────────────────┐         ║
║  │ Template       │ Purpose                 │ Temperature        │         ║
║  ├────────────────┼─────────────────────────┼────────────────────┤         ║
║  │ product_search │ Product recommendations │ 0.7 (balanced)     │         ║
║  │ experience     │ Summarize reviews       │ 0.7 (balanced)     │         ║
║  │ comparison     │ Compare products        │ 0.7 (balanced)     │         ║
║  │ creative       │ Fashion suggestions     │ 0.8 (creative)     │         ║
║  │ faq            │ Policy answers          │ 0.3 (factual)      │         ║
║  └────────────────┴─────────────────────────┴────────────────────┘         ║
║                                                                             ║
║  EMBEDDINGS: text-embedding-3-small                                         ║
║  • 1536 dimensions, optimized for semantic similarity                       ║
║  • Used for product vectorization in Weaviate                               ║
║                                                                             ║
╚════════════════════════════════════════════════════════════════════════════╝
```

---

## Slide 10: Live Demo Example

```
╔════════════════════════════════════════════════════════════════════════════╗
║  DEMO: Product Search with Review Analysis                                  ║
╠════════════════════════════════════════════════════════════════════════════╣
║                                                                             ║
║  USER: "Find comfortable running shoes under $80"                           ║
║                                                                             ║
║  ┌─────────────────────────────────────────────────────────────────────┐   ║
║  │ 1. HYBRID QUERY CLASSIFICATION                                       │   ║
║  │    • Rule-based: Detects "running shoes" → product_search            │   ║
║  │    • Extracts: keywords="running shoes", price_max=$80               │   ║
║  │    • Aspect detected: "comfortable" → experience-based query         │   ║
║  └─────────────────────────────────────────────────────────────────────┘   ║
║                           ▼                                                 ║
║  ┌─────────────────────────────────────────────────────────────────────┐   ║
║  │ 2. RRF HYBRID SEARCH (MRR: 0.859)                                    │   ║
║  │    • BM25: keyword matches for "running shoes"                       │   ║
║  │    • Vector: semantic matches for comfort concepts                   │   ║
║  │    • RRF Fusion: Score = Σ 1/(60 + rank)                             │   ║
║  └─────────────────────────────────────────────────────────────────────┘   ║
║                           ▼                                                 ║
║  ┌─────────────────────────────────────────────────────────────────────┐   ║
║  │ 3. REVIEW RETRIEVAL                                                  │   ║
║  │    • BM25 search on reviews for "comfortable", "cushion", "support"  │   ║
║  │    • Filter: verified_purchase=true, sorted by helpful_vote          │   ║
║  │    • Top 5 relevant reviews per product                              │   ║
║  └─────────────────────────────────────────────────────────────────────┘   ║
║                           ▼                                                 ║
║  ┌─────────────────────────────────────────────────────────────────────┐   ║
║  │ 4. LLM RESPONSE GENERATION                                           │   ║
║  │    Context: Products + Reviews + User Query                          │   ║
║  │                                                                      │   ║
║  │    "I found 3 great options for comfortable running shoes under $80. │   ║
║  │     The Nike Air Max is highly rated for cushioning, with customers  │   ║
║  │     praising its arch support. The Adidas Ultraboost offers..."      │   ║
║  └─────────────────────────────────────────────────────────────────────┘   ║
║                                                                             ║
╚════════════════════════════════════════════════════════════════════════════╝
```

---

## Slide 11: Benchmark Results

```
╔════════════════════════════════════════════════════════════════════════════╗
║  BENCHMARK RESULTS (V2 - 252 Queries)                                       ║
╠════════════════════════════════════════════════════════════════════════════╣
║                                                                             ║
║  CLASSIFICATION ACCURACY                                                    ║
║  ┌────────────────┬──────────┬──────────┬───────────────────────────────┐  ║
║  │ Method         │ Accuracy │ F1-Score │ Avg Time                      │  ║
║  ├────────────────┼──────────┼──────────┼───────────────────────────────┤  ║
║  │ Rule-based     │   56%    │  0.488   │ 1.5ms (fast!)                 │  ║
║  │ LLM-only       │   80%    │  0.705   │ 357ms                         │  ║
║  │ Hybrid (Final) │   81%    │  0.719   │ 2.8s (complex queries)        │  ║
║  └────────────────┴──────────┴──────────┴───────────────────────────────┘  ║
║                                                                             ║
║  SEARCH RELEVANCE                                                           ║
║  ┌────────────────────────────┬───────────────────────────────────────────┐║
║  │ Metric                     │ Score                                     │║
║  ├────────────────────────────┼───────────────────────────────────────────┤║
║  │ MRR (Mean Reciprocal Rank) │ 0.859                                     │║
║  │ NDCG@10                    │ 0.873                                     │║
║  │ Precision@5                │ 1.71                                      │║
║  │ Avg Search Latency         │ 449ms                                     │║
║  └────────────────────────────┴───────────────────────────────────────────┘║
║                                                                             ║
║  ROBUSTNESS TESTING                                                         ║
║  ┌────────────────────────────┬───────────────────────────────────────────┐║
║  │ Test Type                  │ Result                                    │║
║  ├────────────────────────────┼───────────────────────────────────────────┤║
║  │ Typo Handling              │ 100% (25/25 queries)                      │║
║  │ Slang Handling             │ 44% (11/25 queries)                       │║
║  └────────────────────────────┴───────────────────────────────────────────┘║
║                                                                             ║
║  LATENCY PERCENTILES                                                        ║
║  • P50: 3.1s  |  P95: 5.5s  |  P99: 13.6s                                  ║
║                                                                             ║
╚════════════════════════════════════════════════════════════════════════════╝
```

---

## Slide 12: Project Structure

```
╔════════════════════════════════════════════════════════════════════════════╗
║  CODE ORGANIZATION                                                          ║
╠════════════════════════════════════════════════════════════════════════════╣
║                                                                             ║
║  amazon-rag-system/                                                         ║
║  │                                                                          ║
║  ├── config/                                                                ║
║  │   └── config.py              # Centralized configuration                 ║
║  │                                                                          ║
║  ├── scripts/                                                               ║
║  │   ├── chatbot.py             # Main entry point (CLI)                    ║
║  │   ├── thesis_e2e_benchmark.py # End-to-end benchmarking                  ║
║  │   ├── thesis_visualizations.py # Chart generation                        ║
║  │   └── setup/                 # Data loading scripts                      ║
║  │                                                                          ║
║  ├── src/                                                                   ║
║  │   ├── rag/                   # Core RAG pipeline                         ║
║  │   │   ├── query_router.py    # Hybrid classification (13 types)         ║
║  │   │   ├── product_search.py  # BM25, Vector, RRF search                 ║
║  │   │   ├── review_retriever.py # Review-first experience queries         ║
║  │   │   ├── context_generator.py # LLM prompt builder                     ║
║  │   │   ├── rag_system.py      # Main orchestrator                         ║
║  │   │   └── handlers/          # Query type handlers                       ║
║  │   ├── llm/                   # OpenAI integration                        ║
║  │   │   ├── llm_client.py      # API wrapper                               ║
║  │   │   └── prompt_templates.py # Response templates                       ║
║  │   └── weaviate_setup/        # Database schema & setup                   ║
║  │                                                                          ║
║  ├── tests/                     # 61 unit tests (100% pass)                 ║
║  ├── docs/                      # 9 documentation guides                    ║
║  └── data/                      # Benchmark results & charts                ║
║                                                                             ║
╚════════════════════════════════════════════════════════════════════════════╝
```

---

## Slide 13: Technologies Used

```
╔════════════════════════════════════════════════════════════════════════════╗
║  TECHNOLOGY STACK                                                           ║
╠════════════════════════════════════════════════════════════════════════════╣
║                                                                             ║
║  ┌─────────────────┬─────────────────────────────────────────────────┐     ║
║  │ Category        │ Technology                                      │     ║
║  ├─────────────────┼─────────────────────────────────────────────────┤     ║
║  │ Language        │ Python 3.11+                                    │     ║
║  │ Vector Database │ Weaviate (Docker) - HNSW + BM25                 │     ║
║  │ LLM Provider    │ OpenAI GPT-4o-mini ($0.15/1M tokens)            │     ║
║  │ Embeddings      │ text-embedding-3-small (1536 dims)              │     ║
║  │ Containerization│ Docker, Docker Compose                          │     ║
║  │ Testing         │ pytest (61 tests, 100% pass)                    │     ║
║  │ Environment     │ python-dotenv                                   │     ║
║  └─────────────────┴─────────────────────────────────────────────────┘     ║
║                                                                             ║
║  KEY LIBRARIES:                                                             ║
║  ┌─────────────────────────────────────────────────────────────────────┐   ║
║  │ • weaviate-client  - Vector database client with hybrid search      │   ║
║  │ • openai           - LLM API for classification + generation        │   ║
║  │ • tqdm             - Progress bars for data loading                 │   ║
║  │ • difflib          - Fuzzy matching for typo handling               │   ║
║  │ • pytest           - Unit and integration testing                   │   ║
║  └─────────────────────────────────────────────────────────────────────┘   ║
║                                                                             ║
║  DATA SOURCE: Amazon Reviews Dataset (Clothing, Shoes & Jewelry)            ║
║  • 50,000 products  |  9M+ reviews  |  15 real brands tested               ║
║                                                                             ║
╚════════════════════════════════════════════════════════════════════════════╝
```

---

## Slide 14: Challenges & Solutions

```
╔════════════════════════════════════════════════════════════════════════════╗
║  CHALLENGES & SOLUTIONS                                                     ║
╠════════════════════════════════════════════════════════════════════════════╣
║                                                                             ║
║  CHALLENGE 1: Large Dataset (9M+ reviews)                                   ║
║  ✅ Solution: BM25-only indexing for reviews (no vectorization costs)       ║
║              Products vectorized, reviews keyword-searchable                ║
║                                                                             ║
║  CHALLENGE 2: Query Classification Accuracy                                 ║
║  ✅ Solution: Hybrid approach - fast rules (56%) + LLM fallback (80%)       ║
║              Combined accuracy: 81% on challenging test set                 ║
║                                                                             ║
║  CHALLENGE 3: Typos & Misspellings in User Queries                          ║
║  ✅ Solution: Fuzzy matching with difflib (100% typo handling)              ║
║              "comfortble" → "comfortable", "runing" → "running"             ║
║                                                                             ║
║  CHALLENGE 4: Slang & Informal Language (44% handling)                      ║
║  ⚠️ Partial: LLM helps but remains area for improvement                     ║
║              "fire kicks" → shoes, "drip" → stylish                         ║
║                                                                             ║
║  CHALLENGE 5: Keyword vs Semantic Search Trade-off                          ║
║  ✅ Solution: RRF Hybrid Search combining both methods                      ║
║              MRR: 0.859, NDCG@10: 0.873                                     ║
║                                                                             ║
║  CHALLENGE 6: LLM Costs & Rate Limits                                       ║
║  ✅ Solution: GPT-4o-mini ($0.15/1M tokens), retry logic, caching           ║
║                                                                             ║
╚════════════════════════════════════════════════════════════════════════════╝
```

---

## Slide 15: Future Improvements

```
╔════════════════════════════════════════════════════════════════════════════╗
║  FUTURE IMPROVEMENTS                                                        ║
╠════════════════════════════════════════════════════════════════════════════╣
║                                                                             ║
║  CURRENT LIMITATIONS:                                                       ║
║  • Slang handling: 44% (needs improvement)                                 ║
║  • CLI interface only (no web UI)                                          ║
║  • Single language (English only)                                          ║
║                                                                             ║
║  ─────────────────────────────────────────────────────────────────────────  ║
║                                                                             ║
║  NEAR-TERM IMPROVEMENTS:                                                    ║
║  • Web UI (Streamlit/Flask) for better user experience                     ║
║  • Improved slang dictionary and informal language handling                ║
║  • Response streaming for real-time display                                ║
║  • Advanced caching layer for repeated queries                             ║
║                                                                             ║
║  MEDIUM-TERM IMPROVEMENTS:                                                  ║
║  • Multi-language support (Turkish, Spanish, etc.)                         ║
║  • Image-based product search (CLIP integration)                           ║
║  • User preference learning and personalization                            ║
║  • A/B testing framework for search algorithms                             ║
║                                                                             ║
║  LONG-TERM VISION:                                                          ║
║  • Fine-tuned domain-specific LLM for fashion/retail                       ║
║  • Real-time inventory integration                                         ║
║  • Voice interface support                                                 ║
║  • Cross-category product recommendations                                  ║
║                                                                             ║
╚════════════════════════════════════════════════════════════════════════════╝
```

---

## Slide 16: Conclusion

```
╔════════════════════════════════════════════════════════════════════════════╗
║  CONCLUSION                                                                 ║
╠════════════════════════════════════════════════════════════════════════════╣
║                                                                             ║
║  WHAT WE BUILT:                                                             ║
║  A Hybrid Search-Augmented RAG-based Product Discovery & QA System that:                        ║
║                                                                             ║
║  ✅ Understands natural language with hybrid classification (81%)           ║
║  ✅ Combines keyword + semantic search with RRF (MRR: 0.859)                ║
║  ✅ Analyzes 9M+ customer reviews for experience questions                  ║
║  ✅ Generates helpful, conversational responses (GPT-4o-mini)               ║
║  ✅ Handles 13 different query types + 28 FAQ categories                    ║
║  ✅ Robust against typos (100% handling)                                    ║
║                                                                             ║
║  ─────────────────────────────────────────────────────────────────────────  ║
║                                                                             ║
║  KEY LEARNINGS:                                                             ║
║  • RAG > Pure LLM for factual, grounded e-commerce responses               ║
║  • Hybrid classification (rule + LLM) balances speed and accuracy          ║
║  • RRF search outperforms single methods (BM25 or Vector alone)            ║
║  • Cost optimization: BM25-only reviews saves significant embedding costs   ║
║                                                                             ║
║  METRICS SUMMARY:                                                           ║
║  ┌────────────────────────┬────────────────────────────────────────────┐   ║
║  │ Classification         │ 81% accuracy (hybrid)                      │   ║
║  │ Search Relevance       │ MRR 0.859, NDCG@10 0.873                   │   ║
║  │ Robustness             │ 100% typos, 44% slang                      │   ║
║  │ Unit Tests             │ 61/61 passing (100%)                       │   ║
║  └────────────────────────┴────────────────────────────────────────────┘   ║
║                                                                             ║
║  ═══════════════════════════════════════════════════════════════════════   ║
║                                                                             ║
║                           THANK YOU!                                        ║
║                          Questions?                                         ║
║                                                                             ║
╚════════════════════════════════════════════════════════════════════════════╝
```

---

## Speaker Notes

### Slide 1 (Title)
- Introduce yourself and your advisor
- Project: "Hybrid Search-Augmented RAG-Based Product Discovery and QA System"
- Emphasize the hybrid approach: BM25 + Vector search combined with LLM

### Slide 2 (Problem)
- Traditional e-commerce search has real limitations users face daily
- Give concrete examples: "comfy shoes" vs "comfortable footwear"
- The solution combines the best of retrieval AND generation

### Slide 3 (RAG)
- Explain RAG concept simply: "Retrieve first, then generate"
- LLM alone hallucinates; database alone doesn't understand language
- RAG = grounded, accurate, conversational responses

### Slide 4 (Architecture)
- Walk through components top to bottom
- Emphasize the modular, layered design
- Highlight the hybrid classification approach (rule + LLM)

### Slide 5 (Search)
- This is a KEY INNOVATION - explain RRF clearly
- BM25 = exact keyword matching, Vector = meaning/semantic matching
- RRF mathematically combines rankings: Score = Σ 1/(k + rank)
- Show concrete example of how this helps

### Slide 6 (Query Types)
- 13 query types with hybrid classification
- Fast rule-based patterns handle 80% of queries (1.5ms!)
- LLM fallback for complex/ambiguous cases (357ms)
- Combined approach achieves 81% accuracy

### Slide 7 (Experience Flow)
- Special handling for "Is it comfortable?" type questions
- Reviews searched FIRST via BM25, then products fetched
- This is novel - most systems search products first

### Slide 8 (Database)
- Two collections with different indexing strategies
- Products: vectorized (semantic search possible)
- Reviews: BM25-only (major cost savings!)
- Explain the design decision reasoning

### Slide 9 (LLM)
- GPT-4o-mini: best price/performance ratio
- Two purposes: classification fallback + response generation
- Different temperatures for different query types
- Embeddings: text-embedding-3-small for product vectors

### Slide 10 (Demo)
- Walk through a real query example step by step
- Show each stage: classification → search → reviews → response
- Highlight the RRF fusion score calculation

### Slide 11 (Benchmark Results)
- Present actual benchmark numbers honestly
- Classification: 81% on a HARD test set (typos, slang, edge cases)
- Search: MRR 0.859 is strong relevance
- Robustness: 100% typo handling, 44% slang (area for improvement)

### Slide 12 (Structure)
- Clean, modular code organization
- Highlight key files and their purposes
- 61 unit tests all passing

### Slide 13 (Tech Stack)
- Industry-standard technologies
- All open source except OpenAI API
- Real Amazon dataset: 50K products, 9M+ reviews

### Slide 14 (Challenges)
- Real engineering problems and practical solutions
- Be honest about partial solutions (slang: 44%)
- Shows practical problem-solving skills

### Slide 15 (Future)
- Acknowledge current limitations
- Show clear roadmap for improvements
- Demonstrates awareness and forward thinking

### Slide 16 (Conclusion)
- Summarize key achievements with metrics
- Highlight main learnings
- Thank the audience and open for questions
