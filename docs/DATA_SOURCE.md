# Data Source and Statistics - Technical Documentation

## 1. Introduction

This document provides comprehensive technical documentation of the data sources, filtering pipeline, and statistical characteristics of the datasets used in the Amazon Fashion RAG System. Understanding the data foundation is essential for interpreting system behavior and benchmark results.

---

## 2. Original Data Source

### 2.1 Amazon Reviews 2023 Dataset

The system uses the **Amazon Reviews 2023** dataset, a widely-used academic resource for e-commerce and NLP research.

**Dataset Details:**

| Attribute | Value |
|-----------|-------|
| Dataset Name | Amazon Reviews 2023 |
| Category | Clothing, Shoes, and Jewelry |
| Source | McAuley Lab (UCSD) |
| Format | JSONL (JSON Lines) |
| License | Academic/Research Use |

**Original Files:**

| File | Description | Size | Records |
|------|-------------|------|---------|
| `Clothing_Shoes_and_Jewelry.jsonl` | Customer reviews | ~2GB | ~66 million |
| `meta_Clothing_Shoes_and_Jewelry.jsonl` | Product metadata | ~500MB | ~115,000 |

### 2.2 Review Data Schema (Original)

Each review in the original dataset contains:

```json
{
    "rating": 5.0,
    "title": "Great product!",
    "text": "I love this item. Perfect fit and comfortable...",
    "images": [],
    "asin": "B07EXAMPLE",
    "parent_asin": "B07PARENT",
    "user_id": "AEXAMPLEUSER123",
    "timestamp": 1672531200000,
    "verified_purchase": true,
    "helpful_vote": 42
}
```

**Field Descriptions:**

| Field | Type | Description |
|-------|------|-------------|
| `rating` | float | Customer rating (1.0 - 5.0) |
| `title` | string | Review headline |
| `text` | string | Full review content |
| `images` | array | User-uploaded images (not indexed) |
| `asin` | string | Product variant identifier |
| `parent_asin` | string | Parent product identifier |
| `user_id` | string | Anonymous reviewer ID |
| `timestamp` | int | Unix timestamp (milliseconds) |
| `verified_purchase` | bool | Purchase verification status |
| `helpful_vote` | int | Count of "helpful" votes |

### 2.3 Product Metadata Schema (Original)

```json
{
    "main_category": "Clothing, Shoes & Jewelry",
    "title": "Women's Running Shoes",
    "average_rating": 4.3,
    "rating_number": 1250,
    "features": ["Lightweight", "Breathable mesh"],
    "description": ["Comfortable running shoes..."],
    "price": 59.99,
    "images": [{"large": "url", "thumb": "url"}],
    "videos": [],
    "store": "Nike",
    "categories": ["Women", "Shoes", "Running"],
    "details": {"Material": "Synthetic", "Sole": "Rubber"},
    "parent_asin": "B07PARENT",
    "bought_together": null
}
```

---

## 3. Data Filtering Pipeline

### 3.1 Filtering Rationale

Raw Amazon data contains noise, spam, and low-quality entries. A filtering pipeline ensures data quality for the RAG system:

```
Original Dataset
      |
      v
+------------------+
|  Product Filter  |  --> Removes products without sufficient reviews
+------------------+
      |
      v
+------------------+
|  Review Filter   |  --> Keeps only verified, substantial reviews
+------------------+
      |
      v
+------------------+
|  Consistency     |  --> Ensures product-review linkage
|  Validation      |
+------------------+
      |
      v
Filtered Dataset
```

### 3.2 Product Filtering Criteria

| Criterion | Threshold | Rationale |
|-----------|-----------|-----------|
| Minimum Rating Count | >= 20 reviews | Ensures statistical significance |
| Minimum Average Rating | >= 3.0 stars | Excludes systematically poor products |
| Minimum Price | >= $5.00 | Filters very low-value items |
| Maximum Price | <= $500.00 | Focuses on typical consumer purchases |
| Maximum Products | 50,000 | Computational resource constraint |

**Selection Priority:** Products are selected by highest `rating_number` (review count) to prioritize well-reviewed items.

### 3.3 Review Filtering Criteria

| Criterion | Threshold | Rationale |
|-----------|-----------|-----------|
| Verified Purchase | Required (true) | Ensures authentic buyer feedback |
| Minimum Text Length | >= 50 characters | Filters low-information reviews |
| Product Linkage | Must exist in filtered products | Maintains data consistency |

### 3.4 Implementation

The filtering is implemented in `scripts/setup/filter_data.py`:

```python
# Configuration from config/config.py
SAMPLING_CONFIG = {
    'max_products': 50000,
    'min_rating_count': 20,
    'min_avg_rating': 3.0,
    'min_price': 5.0,
    'max_price': 500.0,
    'verified_only': True,
    'min_text_length': 50
}
```

---

## 4. Filtered Dataset Statistics

### 4.1 Overall Statistics

| Metric | Value |
|--------|-------|
| **Total Products** | 50,000 |
| **Total Reviews** | 9,015,456 |
| **Products with Reviews** | 48,876 (97.75%) |
| **Products without Reviews** | 1,124 (2.25%) |
| **Average Reviews per Product** | 180.3 |
| **Verified Purchase Rate** | 100% |

### 4.2 Processing Statistics

| Metric | Value |
|--------|-------|
| Original Products Processed | 115,894 |
| Original Reviews Processed | 66,033,346 |
| Product Retention Rate | 43.1% (50K / 115K) |
| Review Retention Rate | 13.7% (9M / 66M) |

### 4.3 Rating Distribution

| Rating | Count (Approx) | Percentage |
|--------|----------------|------------|
| 5 stars | ~4,950,000 | 55% |
| 4 stars | ~1,803,000 | 20% |
| 3 stars | ~901,500 | 10% |
| 2 stars | ~631,000 | 7% |
| 1 star | ~720,000 | 8% |

This distribution shows typical e-commerce positive skew - most purchases result in satisfaction.

### 4.4 Review Text Statistics

| Metric | Value |
|--------|-------|
| Average Review Length | 150-300 words |
| Minimum Review Length | 50 characters (filtered) |
| Maximum Review Length | ~5000 words |
| Primary Language | English (99%+) |

### 4.5 Product Category Distribution

Top categories in the filtered dataset:

| Category | Approximate % |
|----------|---------------|
| Women's Clothing | 35% |
| Men's Clothing | 25% |
| Shoes | 20% |
| Accessories | 12% |
| Jewelry | 8% |

---

## 5. Storage Architecture

### 5.1 File Storage

| File | Location | Format | Size |
|------|----------|--------|------|
| `sampled_products.jsonl` | `data/` | JSONL | ~50MB |
| `sampled_reviews.jsonl` | `data/` | JSONL | ~2GB |
| `sampling_info.json` | `data/` | JSON | ~1KB |

### 5.2 Weaviate Collections

| Collection | Records | Vector Storage | BM25 Index | Total |
|------------|---------|----------------|------------|-------|
| `AmazonProducts` | 50,000 | ~250MB | ~50MB | ~300MB |
| `AmazonReviews` | 9,015,456 | None | ~900MB | ~900MB |

**Total Weaviate Storage:** ~1.2GB

### 5.3 Storage Design Decisions

**Products Collection:**
- Uses `text-embedding-3-small` for vector embeddings
- Enables hybrid search (vector + BM25)
- Higher storage cost justified by search quality needs

**Reviews Collection:**
- No vector embeddings (`Configure.Vectorizer.none()`)
- BM25-only search
- Saves ~45GB of vector storage (9M x 5KB/vector)

---

## 6. Data Quality Characteristics

### 6.1 Strengths

| Aspect | Description |
|--------|-------------|
| **Authenticity** | 100% verified purchases only |
| **Volume** | 9M+ reviews provide comprehensive coverage |
| **Recency** | 2023 dataset reflects current trends |
| **Diversity** | 50K products across multiple categories |
| **Quality Filter** | Minimum 50-char reviews remove noise |

### 6.2 Limitations

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| English-only | Limited multilingual support | Future: add language detection |
| Category-specific | Vocabulary tailored to fashion | Domain adaptation for other categories |
| Review bias | Positive skew in ratings | Diverse review sampling function |
| No images | Review images not indexed | Future: multimodal embeddings |

### 6.3 Data Freshness

| Aspect | Status |
|--------|--------|
| Dataset Version | Amazon Reviews 2023 |
| Filtering Date | November 2025 |
| Last Weaviate Load | November 2025 |

---

## 7. Relationship Diagrams

### 7.1 Entity Relationship

```
+------------------+          +------------------+
|  AmazonProducts  |          |  AmazonReviews   |
+------------------+          +------------------+
| parent_asin (PK) |<-------->| parent_asin (FK) |
| title            |    1:N   | rating           |
| description      |          | text             |
| price            |          | title            |
| average_rating   |          | helpful_vote     |
| features         |          | verified_purchase|
| categories       |          | timestamp        |
| store            |          | user_id          |
+------------------+          +------------------+
```

### 7.2 Data Flow

```
Raw JSONL Files
      |
      +---> filter_data.py ---> sampled_*.jsonl
                                      |
      +-------------------------------+
      |                               |
      v                               v
load_products_only.py         load_reviews_robust.py
      |                               |
      v                               v
AmazonProducts (Weaviate)     AmazonReviews (Weaviate)
      |                               |
      +---------------+---------------+
                      |
                      v
              RAG Pipeline
                      |
                      v
              User Queries
```

---

## 8. Benchmark Dataset

### 8.1 Overview

Separate from the product/review data, a benchmark dataset tests system capabilities:

| File | Location | Format |
|------|----------|--------|
| `benchmark_dataset_v2.json` | `data/` | JSON |

### 8.2 Benchmark Categories

| Category | Count | Purpose |
|----------|-------|---------|
| Query Classification | 100 | Test 13 query intent types |
| Robustness - Typos | 25 | Misspelled word handling |
| Robustness - Slang | 25 | Informal language handling |
| Multi-Turn Conversations | 30 | Context retention testing |
| Edge Cases | 20 | Empty/malicious input handling |
| Search Relevance | 30 | MRR/NDCG metric testing |
| LLM Quality | 22 | Response quality evaluation |
| **Total** | **252** | - |

### 8.3 Real Brands in Benchmark

The benchmark uses real brand names from the dataset:
- Amazon Essentials, Adidas, New Balance
- Calvin Klein, Nautica, Skechers
- Columbia, Hanes, Clarks
- Levi's, ASICS, Tommy Hilfiger
- Under Armour, Dickies, Disney

---

## 9. Data Access Patterns

### 9.1 Common Query Patterns

| Pattern | Collection | Method | Use Case |
|---------|------------|--------|----------|
| Product search | AmazonProducts | Hybrid (RRF) | "Find running shoes" |
| Product lookup | AmazonProducts | Filter by ASIN | Get product details |
| Review search | AmazonReviews | BM25 | "comfortable reviews" |
| Product reviews | AmazonReviews | Filter by parent_asin | Get reviews for product |
| Experience query | AmazonReviews | BM25 + aspect expansion | "Does it run small?" |

### 9.2 Index Utilization

**AmazonProducts:**
- Vector index: Semantic similarity search
- BM25 index: Keyword matching
- Property filters: price, rating, category

**AmazonReviews:**
- BM25 index: title + text search
- Property filters: rating, verified_purchase, parent_asin

---

## 10. Reproducibility

### 10.1 Data Pipeline Scripts

| Script | Purpose | Location |
|--------|---------|----------|
| `filter_data.py` | Filter raw data | `scripts/setup/` |
| `load_products_only.py` | Load products to Weaviate | `scripts/setup/` |
| `load_reviews_robust.py` | Load reviews to Weaviate | `scripts/setup/` |
| `setup_weaviate.py` | Initialize collections | `scripts/setup/` |

### 10.2 Configuration

All filtering parameters are centralized in `config/config.py`:

```python
SAMPLING_CONFIG = {
    'max_products': 50000,
    'min_rating_count': 20,
    'min_avg_rating': 3.0,
    'min_price': 5.0,
    'max_price': 500.0,
    'verified_only': True,
    'min_text_length': 50
}
```

### 10.3 Checkpointing

The review loading script (`load_reviews_robust.py`) supports:
- Automatic checkpointing every 50,000 reviews
- Resume from interruption
- Graceful shutdown handling

---

## 11. Summary Statistics Table

| Metric | Products | Reviews |
|--------|----------|---------|
| Total Records | 50,000 | 9,015,456 |
| Source Records | 115,894 | 66,033,346 |
| Retention Rate | 43.1% | 13.7% |
| Storage (Weaviate) | ~300MB | ~900MB |
| Vector Embeddings | Yes | No |
| Search Method | Hybrid (RRF) | BM25 only |
| Load Time | ~30 min | ~2-3 hours |

---

## Related Documentation

- [REVIEW_RETRIEVAL.md](REVIEW_RETRIEVAL.md) - Review search implementation
- [SEARCH_METHODS.md](SEARCH_METHODS.md) - Search strategy comparison
- [ARCHITECTURE.md](ARCHITECTURE.md) - System architecture overview
- [data/README.md](../data/README.md) - Data folder structure
