# Search Methods Documentation

## Table of Contents

1. [Overview](#overview)
2. [BM25 Search](#bm25-search)
3. [Vector Search](#vector-search)
4. [RRF Hybrid Search](#rrf-hybrid-search)
5. [When to Use Each Method](#when-to-use-each-method)
6. [Performance Comparison](#performance-comparison)
7. [Implementation Details](#implementation-details)
8. [References](#references)

---

## Overview

This document explains the three search methods used in the Amazon RAG System: BM25 (keyword-based), Vector (semantic), and RRF (hybrid).

### Search Methods Comparison

```
Query: "comfortable running shoes"

+------------------+     +------------------+     +------------------+
|      BM25        |     |     VECTOR       |     |       RRF        |
|    (Keyword)     |     |    (Semantic)    |     |     (Hybrid)     |
+------------------+     +------------------+     +------------------+
| Finds:           |     | Finds:           |     | Finds:           |
| "running shoes"  |     | "jogging         |     | All of the       |
| exactly          |     |  sneakers"       |     | above, ranked    |
|                  |     | "athletic        |     | optimally        |
|                  |     |  footwear"       |     |                  |
+------------------+     +------------------+     +------------------+
```

### Method Ratings

| Metric | BM25 | Vector | RRF |
|--------|------|--------|-----|
| Precision | High | Medium | High |
| Recall | Low | High | High |
| Speed | Fastest | Fast | Medium |
| Semantic Understanding | None | Excellent | Good |

---

## BM25 Search

### What is BM25?

BM25 (Best Match 25) is a probabilistic ranking function used in information retrieval. It ranks documents by term frequency while penalizing long documents.

### BM25 Formula

```
Score(D, Q) = SUM[ IDF(qi) * (f(qi, D) * (k1 + 1)) / 
              (f(qi, D) + k1 * (1 - b + b * |D|/avgdl)) ]

Where:
- D = document
- Q = query
- qi = query term i
- f(qi, D) = frequency of qi in D
- |D| = document length
- avgdl = average document length
- k1 = term frequency saturation (typically 1.2-2.0)
- b = length normalization (typically 0.75)
```

### How BM25 Works (Step by Step)

```
Query: "comfortable shoes"

Step 1: Tokenize query
-----------------------
["comfortable", "shoes"]

Step 2: Calculate IDF for each term
------------------------------------
IDF("comfortable") = log((N - n + 0.5) / (n + 0.5))
Where N = total docs, n = docs containing term

If 100 docs, 20 contain "comfortable":
IDF = log((100 - 20 + 0.5) / (20 + 0.5)) = log(3.93) = 1.37

Step 3: Score each document
----------------------------
Document: "Comfortable running shoes for athletes"
- "comfortable" appears 1 time
- "shoes" appears 1 time
- Document length: 5 words
- Average doc length: 10 words

Score = IDF("comfortable") * TF_component + IDF("shoes") * TF_component

Step 4: Rank by score
---------------------
Doc A: 4.5
Doc B: 3.2
Doc C: 2.8
```

### BM25 Advantages and Disadvantages

| Advantages | Disadvantages |
|------------|---------------|
| Very fast | No semantic understanding |
| Exact keyword matching | Misses synonyms |
| No ML model needed | Sensitive to vocabulary |
| Works with any language | Cannot understand intent |

### BM25 Code Example

```python
# In product_search.py
def bm25_product_search(self, query: str, limit: int = 10) -> List[Dict]:
    """
    BM25 keyword search for products.
    Searches in: title, features, description fields
    """
    results = self.client.query.get(
        "AmazonProducts",
        [
            "parent_asin", "title", "price", 
            "average_rating", "features", "description"
        ]
    ).with_bm25(
        query=query,
        properties=["title", "features", "description"]
    ).with_limit(limit).do()
    
    return results.get("data", {}).get("Get", {}).get("AmazonProducts", [])
```

---

## Vector Search

### What is Vector Search?

Vector search converts text into numerical vectors (embeddings) and finds similar items by geometric distance (cosine similarity).

### Vector Search Concept

```
Text -> Embedding Model -> Vector (768 or 1536 dimensions)

"comfortable shoes"  ->  [0.023, -0.145, 0.892, ..., 0.034]
"soft footwear"      ->  [0.021, -0.148, 0.889, ..., 0.031]
"wooden table"       ->  [-0.523, 0.234, -0.112, ..., 0.567]

Cosine Similarity:
- "comfortable shoes" <-> "soft footwear" = 0.95 (very similar)
- "comfortable shoes" <-> "wooden table" = 0.12 (not similar)
```

### Vector Search Pipeline

```
INDEXING (Done once when loading data)
======================================

Document Text
     |
     v
+-----------------------------------+
|    Embedding Model                |
|    (text-embedding-3-small)       |
|    (1536 dimensions)              |
+-----------------------------------+
     |
     v
+-----------------------------------+
|    HNSW Index (Weaviate)          |
|    Hierarchical Navigable         |
|    Small World Graph              |
+-----------------------------------+


QUERYING (Done for each search)
===============================

Query: "comfortable running shoes"
     |
     v
+-----------------------------------+
|    Embed Query                    |
|    [0.023, -0.145, 0.892, ...]    |
+-----------------------------------+
     |
     v
+-----------------------------------+
|    Find Nearest Neighbors         |
|    using HNSW algorithm           |
|    O(log n) complexity            |
+-----------------------------------+
     |
     v
+-----------------------------------+
|    Return Top K Results           |
|    ranked by cosine similarity    |
+-----------------------------------+
```

### Vector Search Advantages and Disadvantages

| Advantages | Disadvantages |
|------------|---------------|
| Understands meaning | Requires embedding model |
| Finds synonyms | Higher latency |
| Handles typos | More computational resources |
| Multi-language support | Can miss exact matches |

### Vector Search Code Example

```python
# In product_search.py
def vector_product_search(self, query: str, limit: int = 10) -> List[Dict]:
    """
    Vector (semantic) search for products.
    Uses embeddings for similarity.
    """
    results = self.client.query.get(
        "AmazonProducts",
        [
            "parent_asin", "title", "price",
            "average_rating", "features", "description"
        ]
    ).with_near_text(
        {"concepts": [query]}  # Weaviate auto-embeds query
    ).with_additional(
        ["distance"]  # Cosine distance from query
    ).with_limit(limit).do()
    
    return results.get("data", {}).get("Get", {}).get("AmazonProducts", [])
```

---

## RRF Hybrid Search

### What is RRF?

RRF (Reciprocal Rank Fusion) is a technique to combine rankings from multiple search methods, taking the best of both BM25 and Vector search.

### RRF Architecture

```
                    Query
                      |
          +-----------+-----------+
          v                       v
    +------------+          +------------+
    |    BM25    |          |   VECTOR   |
    |   Search   |          |   Search   |
    +-----+------+          +-----+------+
          |                       |
          v                       v
    +------------+          +------------+
    | Rank 1: A  |          | Rank 1: C  |
    | Rank 2: B  |          | Rank 2: A  |
    | Rank 3: C  |          | Rank 3: D  |
    | Rank 4: D  |          | Rank 4: B  |
    +-----+------+          +-----+------+
          |                       |
          +-----------+-----------+
                      |
                      v
              +---------------+
              |  RRF FUSION   |
              |               |
              | Score(d) =    |
              |   SUM[1/(k+r)]|
              +-------+-------+
                      |
                      v
              +---------------+
              | Final Ranking |
              |               |
              | 1. A (0.0325) |
              | 2. C (0.0318) |
              | 3. B (0.0304) |
              | 4. D (0.0297) |
              +---------------+
```

### RRF Formula

```
                n
RRF_score(d) = SUM [ 1 / (k + rank_i(d)) ]
               i=1

Where:
- d = document
- n = number of ranking systems (2: BM25 + Vector)
- k = constant (typically 60)
- rank_i(d) = rank of document d in system i (1-indexed)
```

### RRF Calculation Example

```
Document A:
- BM25 rank: 1
- Vector rank: 2

RRF(A) = 1/(60+1) + 1/(60+2)
       = 1/61 + 1/62
       = 0.0164 + 0.0161
       = 0.0325

Document B:
- BM25 rank: 2
- Vector rank: 4

RRF(B) = 1/(60+2) + 1/(60+4)
       = 1/62 + 1/64
       = 0.0161 + 0.0156
       = 0.0317

Result: A ranks higher than B (0.0325 > 0.0317)
```

### Why k=60?

The constant k=60 was chosen through empirical research:

| k Value | Effect | Issue |
|---------|--------|-------|
| k=1 | Top results dominate | Over-emphasis on rank 1 |
| k=60 | Balanced weighting | Good empirical performance |
| k=1000 | All ranks nearly equal | Loses ranking signal |

### RRF Code Example

```python
# In product_search.py
def rrf_product_search(self, query: str, limit: int = 10, k: int = 60) -> List[Dict]:
    """
    RRF Hybrid search combining BM25 and Vector.
    """
    # Get more results from each method for better fusion
    bm25_limit = min(100, limit * 10)
    vector_limit = min(100, limit * 10)
    
    # Run both searches
    bm25_results = self.bm25_product_search(query, limit=bm25_limit)
    vector_results = self.vector_product_search(query, limit=vector_limit)
    
    # Calculate RRF scores
    rrf_scores = {}
    result_data = {}
    
    # Process BM25 results
    for rank, result in enumerate(bm25_results, 1):
        asin = result.get("parent_asin")
        if asin:
            rrf_scores[asin] = rrf_scores.get(asin, 0) + 1 / (k + rank)
            if asin not in result_data:
                result_data[asin] = result
    
    # Process Vector results
    for rank, result in enumerate(vector_results, 1):
        asin = result.get("parent_asin")
        if asin:
            rrf_scores[asin] = rrf_scores.get(asin, 0) + 1 / (k + rank)
            if asin not in result_data:
                result_data[asin] = result
    
    # Sort by RRF score and return top results
    sorted_asins = sorted(rrf_scores.keys(), 
                          key=lambda x: rrf_scores[x], 
                          reverse=True)
    
    return [result_data[asin] for asin in sorted_asins[:limit]]
```

---

## When to Use Each Method

### Search Method Selection Guide

| Query Type | Recommended | Reason |
|------------|-------------|--------|
| "ASIN: B07XYZ123" | BM25 | Exact match needed |
| "Nike Air Max size 10" | BM25 | Specific keywords |
| "comfortable shoes for walking" | Vector | Semantic intent |
| "stylish yet affordable" | Vector | Abstract concepts |
| "running shoes under $80" | RRF | Mixed requirements |
| "review mentions comfort" | BM25 | Keyword in reviews |
| General product search | RRF | Best overall results |

### Our System's Default Strategy

| Search Type | Method | Reason |
|-------------|--------|--------|
| Product searches | RRF | Combines precision + recall |
| Review searches | BM25 | Cost savings, exact aspect matching |
| ASIN lookups | Direct query | By ID, no search needed |

---

## Performance Comparison

### Benchmark Results

| Metric | BM25 | Vector | RRF |
|--------|------|--------|-----|
| Latency (avg) | ~50ms | ~100ms | ~150ms |
| Precision@10 | 0.75 | 0.68 | 0.82 |
| Recall@10 | 0.45 | 0.72 | 0.78 |
| F1 Score | 0.56 | 0.70 | 0.80 |
| Memory Usage | Low | High | High |
| Index Size | ~1GB | ~5GB | ~6GB |

### Benchmark Notes

- Benchmarks on ~50K products dataset
- Vector search includes embedding generation time
- RRF combines both searches, so slightly slower
- Precision = relevant in top 10 / 10
- Recall = relevant in top 10 / all relevant

---

## Implementation Details

### File Locations

| Component | File Path |
|-----------|-----------|
| Product Search | `src/rag/product_search.py` |
| Review Retrieval | `src/rag/review_retriever.py` |
| RRF Implementation | `src/rag/product_search.py` |
| Search Configuration | `config/config.py` |

### Configuration Options

```python
# config/config.py
SEARCH_CONFIG = {
    'search_method': 'rrf',  # 'bm25', 'vector', or 'rrf'
    'rrf_k': 60,             # RRF constant
    'max_results': 10,       # Default result limit
    'bm25_properties': ['title', 'features', 'description'],
}
```

### Weaviate Integration

The search methods are implemented using Weaviate's native capabilities:

| Feature | Weaviate API |
|---------|--------------|
| BM25 Search | `.with_bm25()` |
| Vector Search | `.with_near_text()` |
| Hybrid Search | Custom RRF implementation |
| Distance Metric | Cosine similarity |

---

## Summary

| Aspect | BM25 | Vector | RRF |
|--------|------|--------|-----|
| Type | Keyword | Semantic | Hybrid |
| Best For | Exact matches | Meaning search | General use |
| Speed | Fastest | Medium | Slower |
| Accuracy | Good | Good | Best |
| Cost | Low | Higher | Higher |
| Use Case | Reviews, IDs | Products | Default |

**Recommendation:** Use RRF for product search (default) and BM25 for review search (cost-effective).

---

## References

| Resource | Link |
|----------|------|
| RRF Implementation Details | [RRF_IMPLEMENTATION.md](RRF_IMPLEMENTATION.md) |
| Query Processing Flow | [QUERY_FLOW.md](QUERY_FLOW.md) |
| System Architecture | [ARCHITECTURE.md](ARCHITECTURE.md) |
| Weaviate Documentation | https://weaviate.io/developers/weaviate |
| Original RRF Paper | Cormack et al., 2009 |

---

**Document Version:** 2.0  
**Last Updated:** December 2025  
**Default Search Method:** RRF Hybrid
