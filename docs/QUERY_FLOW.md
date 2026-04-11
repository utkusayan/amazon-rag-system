# Query Flow Documentation

## Table of Contents

1. [Overview](#overview)
2. [Query Types and Detection](#query-types-and-detection)
3. [Hybrid Classification Pipeline](#hybrid-classification-pipeline)
4. [Detailed Flow Diagrams](#detailed-flow-diagrams)
5. [Search Method Details](#search-method-details)
6. [Aspect Detection](#aspect-detection)
7. [Response Generation](#response-generation)
8. [Error Handling](#error-handling)
9. [Performance Optimizations](#performance-optimizations)
10. [References](#references)

---

## Overview

This document explains the complete flow of how different query types are processed through the Amazon Fashion RAG system.

### Query Processing Pipeline

```
+------------------+     +------------------+     +------------------+
|   User Input     | --> |  Query Router    | --> | Handler Selection|
+------------------+     +------------------+     +------------------+
                                                          |
                                                          v
+------------------+     +------------------+     +------------------+
|    Response      | <-- |  LLM Generation  | <-- |  Search/Retrieve |
+------------------+     +------------------+     +------------------+
```

### Pipeline Summary

| Step | Component | Description |
|------|-----------|-------------|
| 1 | User Input | Query received from user |
| 2 | Query Router | Classifies query type (97.8% accuracy) |
| 3 | Handler Selection | Routes to appropriate handler |
| 4 | Search/Retrieve | Weaviate RRF search or review retrieval |
| 5 | LLM Generation | Natural language response creation |
| 6 | Response | Final output returned to user |

---

## Query Types and Detection

The hybrid classification system analyzes user input and classifies it into one of **13 types** with **97.8% accuracy**.

### Query Type Reference

| Type | Detection Method | LLM Required | Description |
|------|------------------|--------------|-------------|
| `greeting` | Pattern Match | No | Salutations (hello, hi, hey, howdy) |
| `farewell` | Pattern Match | No | Goodbye messages (bye, see you) |
| `thanks` | Pattern Match | No | Gratitude expressions (thank you, thanks) |
| `product_search` | LLM | Yes | General product discovery |
| `product_details` | LLM | Yes | Specific product information |
| `experience` | LLM | Yes | User reviews and experiences |
| `comparison` | Pattern + LLM | Yes | Compare products (vs, compare, "X or Y?") |
| `recommendation` | LLM | Yes | Product suggestions |
| `availability` | LLM | Yes | Stock and sizing queries |
| `price` | LLM | Yes | Cost inquiries |
| `recency` | Pattern Match | Yes | Latest/newest products |
| `review_quality` | Pattern Match | Yes | Review statistics queries |
| `faq` | LLM | Yes | Fashion/system questions |

### Type Details

#### 1. Greeting

```
Patterns: hello, hi, hey, howdy, hiya, good morning/afternoon/evening
Detection: Quick pattern matching (regex)
Response: Static response (no LLM needed)
```

#### 2. Farewell

```
Patterns: bye, goodbye, see you, later, take care
Detection: Quick pattern matching (regex)
Response: Static response (no LLM needed)
```

#### 3. Thanks

```
Patterns: thank you, thanks, appreciate it, thx
Detection: Quick pattern matching (regex)
Response: Static response (no LLM needed)
```

#### 4. Product Search

```
Patterns: find me, show me, looking for [product]
Detection: LLM classification (default for product queries)
Flow: RRF Search -> Reviews -> LLM Response
```

#### 5. Experience

```
Patterns: is it [quality]?, how does it feel?, how's the fit?
Detection: LLM classification with aspect detection
Flow: Review-first search -> Products from ASINs -> LLM Response
Covers: Comfort, fit, durability, quality, and all aspect questions
```

#### 6. Comparison

```
Patterns: vs, compare, versus, which is better, "X or Y?"
Detection: Pattern match + LLM classification
Flow: Multi-product search -> Side-by-side -> LLM Response
```

#### 7. Recency

```
Patterns: new, newest, latest, recent, just released
Detection: Quick pattern matching
Flow: Product search with recency filter -> LLM Response
```

#### 8. Review Quality

```
Patterns: how many reviews, star rating, 5-star, review count
Detection: Quick pattern matching
Flow: Product search with review stats -> LLM Response
```

---

## Hybrid Classification Pipeline

The system uses a four-stage hybrid classification approach:

```
Input Query
    |
    v
+----------------------------------+
| Stage 1: Quick Pattern Match     |
| - Greeting patterns (regex)      |
| - Thanks patterns (regex)        |
| - Farewell patterns (regex)      |
| Result: Instant match or pass    |
+----------------------------------+
    |
    v
+----------------------------------+
| Stage 2: Semantic Pattern Match  |
| - Recency keywords               |
| - Review quality keywords        |
| - Comparison patterns (vs, or)   |
| Result: Fast match or pass       |
+----------------------------------+
    |
    v
+----------------------------------+
| Stage 3: LLM Classification      |
| - GPT-4o-mini analysis           |
| - Context-aware resolution       |
| - Multi-intent detection         |
| Result: 13-type classification   |
+----------------------------------+
    |
    v
+----------------------------------+
| Stage 4: Fallback Heuristics     |
| - Keyword-based backup           |
| - Default to product_search      |
| Result: Safety net classification|
+----------------------------------+
```

### Classification Performance

| Stage | Accuracy | Speed | Token Cost |
|-------|----------|-------|------------|
| Quick Pattern | 100% (matched) | <1ms | 0 |
| Semantic Pattern | 100% (matched) | <5ms | 0 |
| LLM Classification | 97.8% | 1-2s | ~200-400 |
| Fallback | ~85% | <10ms | 0 |

---

## Detailed Flow Diagrams

### Product Search Flow

```
User: "Find me comfortable running shoes under $80"
                    |
                    v
+---------------------------------------+
|           QUERY ROUTER                |
| - Detect type: product_search         |
| - Extract: aspect="comfort"           |
| - Parse: max_price=$80                |
+---------------------------------------+
                    |
                    v
+---------------------------------------+
|           RRF SEARCH                  |
| - BM25 search: 100 results            |
| - Vector search: 100 results          |
| - RRF fusion: Top 10                  |
| - Price filter: price <= 80           |
+---------------------------------------+
                    |
                    v
+---------------------------------------+
|       REVIEW RETRIEVAL                |
| - For each product ASIN:              |
|   - Get top 5 verified reviews        |
|   - Sort by helpful_vote              |
|   - BM25 search in reviews            |
+---------------------------------------+
                    |
                    v
+---------------------------------------+
|      CONTEXT GENERATION               |
| - Format products (500 tokens max)    |
| - Include review snippets             |
| - Build prompt context                |
+---------------------------------------+
                    |
                    v
+---------------------------------------+
|         LLM GENERATION                |
| - Template: product_search            |
| - Temperature: 0.5                    |
| - Include conversation history        |
+---------------------------------------+
                    |
                    v
Response: "I found 3 great options for comfortable
running shoes under $80! The Nike Air Max is highly
rated for cushioning, and customers mention..."
```

---

### Experience Query Flow (Review-First)

```
User: "Is the Nike Air Max comfortable for all-day walking?"
                    |
                    v
+---------------------------------------+
|           QUERY ROUTER                |
| - Detect type: experience             |
| - Detect aspect: comfort              |
| - Product mention: "Nike Air Max"     |
+---------------------------------------+
                    |
                    v
+---------------------------------------+
|       EXPERIENCE HANDLER              |
| - Review-first strategy activated     |
+---------------------------------------+
                    |
                    v
+---------------------------------------+
|      BM25 REVIEW SEARCH               |
| - Search reviews for:                 |
|   "comfortable comfy cushion          |
|    support walking all-day"           |
| - Get 50 relevant reviews             |
+---------------------------------------+
                    |
                    v
+---------------------------------------+
|      EXTRACT UNIQUE ASINs             |
| - Get parent_asin from reviews        |
| - Deduplicate to get unique           |
| - Limit to top 10 products            |
+---------------------------------------+
                    |
                    v
+---------------------------------------+
|      FETCH PRODUCT DETAILS            |
| - Query products by ASIN list         |
| - Get full product info               |
+---------------------------------------+
                    |
                    v
+---------------------------------------+
|      CONTEXT GENERATION               |
| - Combine products + reviews          |
| - Focus on comfort mentions           |
| - Build experience prompt             |
+---------------------------------------+
                    |
                    v
+---------------------------------------+
|         LLM GENERATION                |
| - Template: experience                |
| - Temperature: 0.5                    |
| - Summarize customer experiences      |
+---------------------------------------+
                    |
                    v
Response: "Based on 23 customer reviews, the Nike
Air Max gets excellent marks for all-day comfort.
Customers frequently mention the cushioning..."
```

---

### Comparison Query Flow

```
User: "Compare Nike vs Adidas running shoes"
                    |
                    v
+---------------------------------------+
|           QUERY ROUTER                |
| - Detect type: comparison             |
| - Extract: brands = [Nike, Adidas]    |
+---------------------------------------+
                    |
                    v
+---------------------------------------+
|       COMPARISON HANDLER              |
| - Multi-product search strategy       |
+---------------------------------------+
                    |
        +-----------+-----------+
        v                       v
+---------------+       +---------------+
| Search Nike   |       | Search Adidas |
| products      |       | products      |
+-------+-------+       +-------+-------+
        |                       |
        +-----------+-----------+
                    |
                    v
+---------------------------------------+
|      GET REVIEWS FOR BOTH             |
| - Top reviews for Nike products       |
| - Top reviews for Adidas products     |
+---------------------------------------+
                    |
                    v
+---------------------------------------+
|      BUILD COMPARISON CONTEXT         |
| - Side-by-side product details        |
| - Customer feedback for each          |
+---------------------------------------+
                    |
                    v
+---------------------------------------+
|         LLM GENERATION                |
| - Template: comparison                |
| - Balanced analysis                   |
+---------------------------------------+
                    |
                    v
Response: "Here's a comparison of Nike vs Adidas:

NIKE:
+ Superior cushioning technology
+ Wider range of styles
- Higher price point

ADIDAS:
+ More eco-friendly options
+ Good durability ratings
- Some fit complaints..."
```

---

### Multi-Intent Query Flow

```
User: "Hi there! Can you show me running shoes?"
                    |
                    v
+---------------------------------------+
|      GREETING DETECTION               |
| - Pattern: /^(hi|hello|hey)/i         |
| - Result: greeting detected           |
+---------------------------------------+
                    |
                    v
+---------------------------------------+
|      INTENT EXTRACTION                |
| - Cleaned: "show me running shoes"    |
| - Primary: product_search             |
+---------------------------------------+
                    |
                    v
+---------------------------------------+
|      MULTI-INTENT RESULT              |
| - query_type: product_search          |
| - secondary_intent: greeting          |
+---------------------------------------+
                    |
                    v
+---------------------------------------+
|      RESPONSE PREFIX                  |
| - Add greeting: "Hello! "             |
| - Process product_search normally     |
+---------------------------------------+
                    |
                    v
Response: "Hello! I found several running shoes..."
```

---

## Search Method Details

### BM25 (Keyword Search)

```python
def bm25_search(query, collection):
    """
    BM25 = Best Match 25
    - Ranks documents by term frequency
    - Penalizes long documents
    - Rewards exact keyword matches
    
    Formula:
    score(D,Q) = SUM[ IDF(qi) * (f(qi,D) * (k1 + 1)) / 
                 (f(qi,D) + k1 * (1 - b + b * |D|/avgdl)) ]
    """
    return client.query.get(collection)
        .with_bm25(query=query, properties=["title", "features", "description"])
        .do()
```

### Vector Search (Semantic)

```python
def vector_search(query, collection):
    """
    Vector Search:
    - Converts query to embedding (768 dimensions)
    - Finds nearest neighbors by cosine similarity
    - Understands meaning, not just keywords
    
    Example:
    "comfortable shoes" ~ "soft footwear" (high similarity)
    """
    return client.query.get(collection)
        .with_near_text({"concepts": [query]})
        .with_additional(["distance"])
        .do()
```

### RRF (Hybrid Search)

```python
def rrf_search(query, collection, k=60):
    """
    RRF = Reciprocal Rank Fusion
    
    Combines BM25 and Vector rankings:
    
    RRF_score(d) = SUM[ 1/(k + rank_i(d)) ]
    
    Where:
    - k = constant (typically 60)
    - rank_i(d) = rank of document d in search i
    
    Example:
    Document X: BM25 rank=5, Vector rank=3
    RRF = 1/(60+5) + 1/(60+3) = 0.0154 + 0.0159 = 0.0313
    """
    bm25_results = bm25_search(query, collection)
    vector_results = vector_search(query, collection)
    
    # Combine and re-rank
    combined = {}
    for rank, doc in enumerate(bm25_results):
        combined[doc.id] = combined.get(doc.id, 0) + 1/(k + rank)
    for rank, doc in enumerate(vector_results):
        combined[doc.id] = combined.get(doc.id, 0) + 1/(k + rank)
    
    return sorted(combined.items(), key=lambda x: x[1], reverse=True)
```

### Search Method Comparison

| Method | Strengths | Weaknesses | Use Case |
|--------|-----------|------------|----------|
| BM25 | Exact matches, fast | No semantic understanding | Specific keywords |
| Vector | Semantic similarity | May miss exact terms | Conceptual queries |
| RRF | Best of both | Slightly more processing | Production default |

---

## Aspect Detection

The system detects product aspects in queries to provide focused responses:

| Aspect | Keywords | Example Query |
|--------|----------|---------------|
| Comfort | comfortable, comfy, cushion, soft, support | "Are these comfortable?" |
| Quality | quality, well-made, durable, sturdy, reliable | "Is the quality good?" |
| Fit | fit, fits, fitting, size, sizing, true to size | "How does it fit?" |
| Style | style, stylish, look, looks, appearance, design | "Does it look good?" |
| Durability | durable, lasting, holds up, wear, worn | "Will these last?" |
| Value | value, worth, price, expensive, cheap, affordable | "Is it worth the price?" |

### Aspect-Based Search Enhancement

When an aspect is detected:

1. Query is enhanced with aspect synonyms
2. Reviews are filtered for aspect mentions
3. LLM response focuses on the specific aspect

---

## Response Generation

### Prompt Template Structure

```
System: You are a helpful shopping assistant for Amazon Fashion...

Context: [Product and review data]

User: [Original query]

Instructions: [Query-type specific instructions]
```

### Temperature Settings by Query Type

| Query Type | Temperature | Behavior |
|------------|-------------|----------|
| greeting | 0.8 | Natural variation |
| faq | 0.3 | Factual, consistent |
| product_search | 0.5 | Balanced |
| experience | 0.5 | Balanced |
| comparison | 0.3 | Factual accuracy |
| recommendation | 0.7 | Creative suggestions |

### Response Templates

| Query Type | Template Focus | Max Tokens |
|------------|----------------|------------|
| product_search | Product features and ratings | 500 |
| experience | Customer review summaries | 500 |
| comparison | Side-by-side analysis | 600 |
| recommendation | Personalized suggestions | 500 |
| faq | Direct factual answers | 400 |

---

## Error Handling

### Error Handling Flow

```
Query Processing
     |
     +---> Weaviate Error?
     |         |
     |         +--> Retry with exponential backoff (3 attempts)
     |                   |
     |                   +--> Fall back to cached results if available
     |
     +---> No Results?
     |         |
     |         +--> Broaden search (remove filters)
     |                   |
     |                   +--> Return "No products found" message
     |
     +---> LLM Error?
               |
               +--> Retry with exponential backoff
                         |
                         +--> Fall back to non-LLM response
                                   |
                                   +--> Return formatted product list
```

### Error Types and Handling

| Error Type | Retry Attempts | Fallback Action |
|------------|----------------|-----------------|
| Weaviate Connection | 3 | Use cached results |
| Weaviate Timeout | 3 | Broaden search |
| No Search Results | 1 | Remove filters, retry |
| LLM API Error | 3 | Format products without LLM |
| LLM Timeout | 2 | Return structured response |
| Rate Limit | 3 (with delay) | Queue request |

---

## Performance Optimizations

### Implemented Optimizations

| Optimization | Impact | Description |
|--------------|--------|-------------|
| Token Limiting | -30% tokens | Context truncated to 500 tokens per product |
| Result Limiting | -20% latency | Max 10 products, 5 reviews per product |
| Conversation Caching | -10% tokens | History limited to 10 turns |
| Parallel Queries | -40% latency | BM25 and Vector run in parallel |
| Early Exit | -90% latency | Greetings and thanks bypass search |
| Pattern Matching | -80% latency | Quick patterns avoid LLM calls |

### Performance Benchmarks

| Operation | Average Time | P95 Time |
|-----------|--------------|----------|
| Quick Pattern Match | <1ms | 2ms |
| Semantic Pattern | <5ms | 10ms |
| Weaviate RRF Search | 100ms | 200ms |
| Review Retrieval | 50ms | 100ms |
| LLM Classification | 1.2s | 2s |
| LLM Response | 1.5s | 3s |
| **Total (with LLM)** | **2-3s** | **4s** |
| **Total (pattern only)** | **<10ms** | **50ms** |

---

## References

| Resource | Link |
|----------|------|
| Architecture Overview | [ARCHITECTURE.md](ARCHITECTURE.md) |
| Search Methods | [SEARCH_METHODS.md](SEARCH_METHODS.md) |
| RRF Implementation | [RRF_IMPLEMENTATION.md](RRF_IMPLEMENTATION.md) |
| LLM Integration | [LLM_INTEGRATION_GUIDE.md](LLM_INTEGRATION_GUIDE.md) |
| FAQ System | [FAQ_SYSTEM.md](FAQ_SYSTEM.md) |

---

**Document Version:** 2.0  
**Last Updated:** December 2025  
**Classification Accuracy:** 97.8%  
**Query Types Supported:** 13
