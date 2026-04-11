# Review Retrieval System - Technical Documentation

## 1. Introduction and Motivation

This document describes the Review Retrieval subsystem of our RAG-based e-commerce chatbot. The system is designed to extract relevant customer reviews from the Weaviate vector database to answer user queries about product experiences, quality, and real-world usage.

### 1.1 Role in the Overall Architecture

In our RAG (Retrieval-Augmented Generation) pipeline, the Review Retrieval module serves a critical function: it provides **real customer experiences** as context for LLM-generated responses. While product metadata provides factual specifications, reviews offer subjective insights that are essential for answering experience-based queries such as:

- "Is this shoe comfortable for all-day wear?"
- "Does this jacket run small?"
- "How durable is this bag after months of use?"

### 1.2 Design Decision: BM25-Only Architecture

A key architectural decision in this system is the use of **BM25 keyword search exclusively** for reviews, without vector embeddings. This contrasts with our `AmazonProducts` collection, which uses hybrid search (vector + BM25).

**Rationale for this decision:**

| Factor | Explanation |
|--------|-------------|
| **Cost Efficiency** | Embedding generation for thousands of reviews would significantly increase operational costs. OpenAI embedding API charges per token, and reviews contain substantial text. |
| **Query Characteristics** | Experience-based queries typically contain specific keywords ("comfortable", "tight", "durable") that BM25 handles effectively. |
| **Latency Requirements** | BM25 search is computationally cheaper and faster than vector similarity search, improving response times. |
| **Storage Optimization** | Each vector embedding requires ~5KB of storage. For large review datasets, this becomes significant. |
| **Sufficient Accuracy** | Our benchmarks showed that enhanced BM25 with query expansion achieves comparable recall to hybrid search for review retrieval tasks. |

This design follows the principle of **asymmetric search strategies**: using the most appropriate retrieval method for each data type rather than applying a uniform approach.

---

## 2. Data Source and Statistics

### 2.1 Amazon Reviews Dataset

The review data originates from the **Amazon Reviews 2023 dataset**, specifically the "Clothing, Shoes, and Jewelry" category. This is a widely-used academic dataset for e-commerce and NLP research.

**Original Dataset:**
- Source: `Clothing_Shoes_and_Jewelry.jsonl`
- Original size: ~66 million reviews
- File size: ~2GB (compressed JSONL format)

### 2.2 Data Filtering Pipeline

Raw reviews undergo a filtering pipeline to ensure data quality:

```
Original Dataset (66M reviews)
        |
        v
    [Filtering Pipeline]
    - Verified purchases only
    - Minimum text length: 50 characters
    - Linked to filtered products only
    - Price range: $5 - $500
        |
        v
Filtered Dataset (9M reviews)
```

**Filtering Criteria:**

| Filter | Value | Rationale |
|--------|-------|-----------|
| Verified Purchase | Required | Ensures authentic buyer feedback |
| Minimum Text Length | 50 chars | Filters low-information reviews |
| Product Link | Required | Only reviews for available products |
| Product Price Range | $5 - $500 | Focuses on typical consumer items |
| Product Min Ratings | 20+ reviews | Ensures sufficient feedback volume |
| Product Min Avg Rating | 3.0+ | Excludes systematically poor products |

### 2.3 Dataset Statistics

| Metric | Value |
|--------|-------|
| **Total Reviews** | 9,015,456 |
| **Total Products** | 50,000 |
| **Products with Reviews** | 48,876 (97.75%) |
| **Average Reviews per Product** | 180.3 |
| **Verified Purchase Rate** | 100% |
| **Source Lines Processed** | 66,033,346 |

### 2.4 Review Distribution Analysis

**Rating Distribution (approximate):**

| Rating | Percentage | Description |
|--------|------------|-------------|
| 5 stars | ~55% | Highly satisfied customers |
| 4 stars | ~20% | Satisfied with minor issues |
| 3 stars | ~10% | Mixed experience |
| 2 stars | ~7% | Dissatisfied |
| 1 star | ~8% | Very dissatisfied |

This distribution is typical for e-commerce platforms, showing positive skew (most purchases result in satisfaction).

### 2.5 Review Text Characteristics

| Characteristic | Typical Value |
|----------------|---------------|
| Average review length | 150-300 words |
| Common topics | Fit, comfort, quality, price, appearance |
| Language | English (99%+) |
| Contains images | Some reviews (not indexed) |

---

## 3. Technical Implementation

### 3.1 Collection Configuration

The `AmazonReviews` collection is configured in Weaviate without vectorization:

```python
# Collection creation (from setup script)
client.collections.create(
    name="AmazonReviews",
    vectorizer_config=Configure.Vectorizer.none(),  # No vector embeddings
    properties=[
        Property(name="parent_asin", data_type=DataType.TEXT),
        Property(name="asin", data_type=DataType.TEXT),
        Property(name="user_id", data_type=DataType.TEXT),
        Property(name="rating", data_type=DataType.NUMBER),
        Property(name="title", data_type=DataType.TEXT),
        Property(name="text", data_type=DataType.TEXT),
        Property(name="verified_purchase", data_type=DataType.BOOL),
        Property(name="helpful_vote", data_type=DataType.NUMBER),
        Property(name="timestamp", data_type=DataType.NUMBER),
    ]
)
```

**Property Descriptions:**

| Property | Type | Description | Indexed |
|----------|------|-------------|---------|
| `parent_asin` | TEXT | Product identifier (links to AmazonProducts) | Yes (filterable) |
| `asin` | TEXT | Specific product variant ASIN | Yes |
| `user_id` | TEXT | Anonymous reviewer identifier | No |
| `rating` | NUMBER | Customer rating (1.0 - 5.0) | Yes (filterable) |
| `title` | TEXT | Review headline/title | Yes (BM25) |
| `text` | TEXT | Full review content | Yes (BM25) |
| `verified_purchase` | BOOL | Whether purchase was verified | Yes (filterable) |
| `helpful_vote` | NUMBER | Count of "helpful" votes | Yes (sortable) |
| `timestamp` | NUMBER | Unix timestamp of submission | Yes (sortable) |

### 3.2 Weaviate BM25 Configuration

Weaviate uses the BM25F (BM25 with Field weights) algorithm for keyword search:

**BM25 Parameters (Weaviate defaults):**
- k1 = 1.2 (term frequency saturation parameter)
- b = 0.75 (document length normalization factor)

**Searchable Fields:**
- `title` - Review headline (higher weight for exact matches)
- `text` - Full review body (main search target)

### 3.3 Data Loading Process

Reviews are loaded using a robust batch import process with checkpoint/resume capability:

```python
# Batch import configuration
batch_size = 500              # Objects per batch
checkpoint_interval = 50000   # Save progress every 50K reviews
max_retries = 5               # Retry failed connections

# UUID generation for deduplication
uuid = generate_uuid5(f"{parent_asin}_{user_id}_{timestamp}")
```

**Loading Statistics:**
- Load time: ~2-3 hours for 9M reviews
- Batch success rate: >99.9%
- Automatic checkpoint/resume on interruption

**Implication:** Any attempt to use `near_text()` or `near_vector()` queries on this collection will fail. Only `bm25()` and `fetch_objects()` queries are supported.

### 3.4 Search Strategy Comparison

| Method | Products Collection | Reviews Collection | Reason |
|--------|--------------------|--------------------|--------|
| Vector Search (`near_text`) | Supported | NOT Supported | Reviews lack embeddings |
| BM25 Search (`bm25`) | Supported | Supported | Primary method for reviews |
| Hybrid Search (RRF) | Supported | NOT Supported | Requires vector component |
| Filtered Fetch (`fetch_objects`) | Supported | Supported | Works with any collection |

### 3.5 Index Storage Comparison

| Collection | Records | Vector Storage | BM25 Index | Total Size |
|------------|---------|----------------|------------|------------|
| AmazonProducts | 50,000 | ~250MB (text-embedding-3-small) | ~50MB | ~300MB |
| AmazonReviews | 9,015,456 | None | ~900MB | ~900MB |

Without vectorization, AmazonReviews saves approximately **45GB** of vector storage (9M reviews x 5KB/vector).

---

## 4. Core Functions

### 4.1 Primary Search Function: enhanced_bm25_search_reviews()

This is the **recommended and primary** method for searching reviews. It implements **automatic query expansion** based on detected aspects, significantly improving recall for domain-specific queries.

```python
def enhanced_bm25_search_reviews(
    client: weaviate.WeaviateClient,
    query: str,
    aspect: Optional[str] = None,
    collection_name: str = "AmazonReviews",
    limit: int = 10,
    min_rating: Optional[float] = None,
    verified_only: bool = False
) -> List[Dict[str, Any]]
```

**Query Expansion Mechanism:**

When an aspect is specified (or auto-detected), the function expands the query with domain-specific synonyms. For example:

- Input query: "comfortable shoes"
- Detected aspect: "comfort"
- Expanded query: "comfortable shoes comfortable comfy soft cushion padding support"

This expansion increases recall by matching reviews that use different vocabulary to express the same concept.

### 4.2 Experience-Based Search: search_reviews_for_experience()

This function is specifically designed for **natural language experience queries**. It performs aspect detection, executes the search, and returns both matching reviews and unique product identifiers for cross-referencing.

```python
def search_reviews_for_experience(
    client: weaviate.WeaviateClient,
    query: str,
    collection_name: str = "AmazonReviews",
    limit: int = 15,
    min_rating: Optional[float] = None,
    return_unique_products: bool = True
) -> Tuple[List[Dict[str, Any]], List[str]]
```

**Return Value:** A tuple containing:
1. List of matching review dictionaries
2. List of unique `parent_asin` values (enabling product detail lookup)

This dual return enables a common pattern: find reviews matching an experience query, then retrieve the corresponding product details to present to the user.

### 4.3 Direct Retrieval Functions

For scenarios where search is not needed (e.g., fetching reviews for a known product), the following functions provide filtered retrieval:

| Function | Use Case | Sorting Strategy |
|----------|----------|------------------|
| `get_top_reviews(parent_asin)` | Display most helpful reviews | helpful_vote DESC, rating DESC, timestamp DESC |
| `get_reviews_by_rating(parent_asin, min_rating)` | Filter by quality threshold | Default ordering |
| `get_diverse_reviews(parent_asin)` | Balanced positive/negative mix | Stratified sampling (4-5 stars + 1-3 stars) |
| `get_review_summary(parent_asin)` | Aggregate statistics | N/A (returns metrics) |

---

## 5. Aspect-Based Query Expansion

### 5.1 Supported Aspects and Keywords

The system maintains a domain-specific vocabulary for the clothing/shoes/jewelry domain:

| Aspect | Expansion Keywords | Query Example |
|--------|-------------------|---------------|
| `comfort` | comfortable, comfy, soft, cushion, padding, support, cozy, snug, hurt, pain | "Are these comfortable?" |
| `fit` | fit, fits, size, sizing, tight, loose, snug, roomy, true to size, runs small, runs large | "Does it run small?" |
| `durability` | durable, durability, lasting, sturdy, quality, well made, fell apart, broke, worn out | "How long does it last?" |
| `style` | style, stylish, look, looks, beautiful, cute, elegant, fashion, design, color | "Does it look good?" |
| `value` | value, price, worth, money, cheap, expensive, affordable, overpriced, bargain | "Is it worth the price?" |
| `material` | material, fabric, leather, cotton, synthetic, texture, breathable, thin, thick | "What's the material quality?" |
| `waterproof` | waterproof, water resistant, rain, wet, moisture, dry | "Is it waterproof?" |
| `warmth` | warm, warmth, cold, winter, insulated, cozy, freezing | "Is it warm enough?" |

### 5.2 Automatic Aspect Detection

The `search_reviews_for_experience()` function automatically detects aspects by scanning the query for keywords:

```python
# Simplified detection logic
query_lower = query.lower()
detected_aspects = []
for aspect, keywords in EXPERIENCE_ASPECT_KEYWORDS.items():
    if any(keyword in query_lower for keyword in keywords):
        detected_aspects.append(aspect)
```

This enables zero-configuration aspect-based search: users can ask natural questions, and the system automatically applies appropriate query expansion.

---

## 6. Data Schema

### 6.1 Review Object Structure

Each review retrieved from the system contains the following fields:

```python
{
    'parent_asin': str,        # Product identifier (links to AmazonProducts)
    'asin': str,               # Specific variant ASIN
    'rating': float,           # Customer rating (1.0 - 5.0)
    'text': str,               # Full review text content
    'title': str,              # Review title/headline
    'verified_purchase': bool, # Whether purchase was verified
    'helpful_vote': int,       # Number of "helpful" votes from other users
    'timestamp': int,          # Unix timestamp of review submission
    'user_id': str             # Anonymous reviewer identifier
}
```

### 6.2 Relationship with Products

Reviews are linked to products via the `parent_asin` field. This enables:
- Fetching all reviews for a specific product
- Reverse lookup: finding products based on review content
- Aggregating review statistics per product

---

## 7. Integration with RAG Pipeline

### 7.1 Query Router Integration

The Query Router (documented in QUERY_FLOW.md) classifies incoming queries and routes them to appropriate handlers. Experience-based queries are routed to the review retrieval subsystem:

```
User Query -> Query Router -> [EXPERIENCE intent detected]
                                    |
                                    v
                          search_reviews_for_experience()
                                    |
                                    v
                          Context Generation (reviews + product details)
                                    |
                                    v
                          LLM Response Generation
```

### 7.2 Context Generation

Retrieved reviews are formatted into context for the LLM. The context generator (documented in ARCHITECTURE.md) combines:
- Review text and ratings
- Product details (if available)
- Aggregated statistics

This combined context enables the LLM to generate informed, evidence-based responses.

---

## 8. Performance Considerations

### 8.1 BM25 Performance Characteristics

| Metric | Typical Value | Notes |
|--------|---------------|-------|
| Query Latency | 10-50ms | Depends on result limit and filter complexity |
| Index Size | ~1KB per review | Text index only, no vectors |
| Memory Usage | Minimal | BM25 index is memory-efficient |

### 8.2 Optimization Strategies

1. **Limit Result Count:** Default limit of 10-15 reviews balances relevance with LLM context window constraints.

2. **Verified Purchase Filter:** Filtering to verified purchases improves review quality and reduces noise.

3. **Rating Filters:** Minimum rating filters can focus on positive experiences when appropriate.

4. **Query Expansion Limits:** Only top 5-7 keywords are used for expansion to prevent query dilution.

---

## 9. Limitations and Future Work

### 9.1 Current Limitations

1. **No Semantic Understanding:** BM25 cannot capture semantic similarity. "Comfortable" will not match "feels great on my feet" without explicit keyword overlap.

2. **Domain-Specific Vocabulary:** The aspect keywords are tailored for clothing/shoes/jewelry. Other domains would require vocabulary adaptation.

3. **No Sentiment Analysis:** The system retrieves reviews by keyword match but does not analyze sentiment. A query for "comfortable" may return both positive and negative reviews mentioning the term.

### 9.2 Potential Improvements

1. **Selective Vectorization:** Embed only high-value reviews (high helpful_vote count) to enable hybrid search while controlling costs.

2. **Dynamic Vocabulary Learning:** Automatically expand aspect vocabularies based on frequently co-occurring terms in reviews.

3. **Sentiment-Aware Retrieval:** Integrate sentiment classification to filter reviews by sentiment polarity.

---

## 10. Function Reference Summary

| Function | Primary Use | Returns |
|----------|-------------|---------|
| `enhanced_bm25_search_reviews()` | General review search with query expansion | `List[Dict]` |
| `search_reviews_for_experience()` | Natural language experience queries | `Tuple[List[Dict], List[str]]` |
| `search_reviews_by_aspect_bm25()` | Aspect-focused search | `Tuple[List[Dict], List[str]]` |
| `bm25_search_reviews()` | Basic keyword search | `List[Dict]` |
| `get_top_reviews()` | Fetch most helpful reviews for a product | `List[Dict]` |
| `get_reviews_by_rating()` | Rating-filtered retrieval | `List[Dict]` |
| `get_diverse_reviews()` | Balanced positive/negative sampling | `List[Dict]` |
| `get_review_summary()` | Aggregate statistics | `Dict` |
| `filter_reviews()` | Post-retrieval filtering by text length | `List[Dict]` |

---

## 11. Deprecated Functions

The following functions exist in the codebase but are non-functional due to the lack of vector embeddings:

| Function | Status | Replacement |
|----------|--------|-------------|
| `vector_search_reviews()` | Non-functional | Use `enhanced_bm25_search_reviews()` |
| `rrf_search_reviews()` | Non-functional | Use `enhanced_bm25_search_reviews()` |

These functions are retained for potential future use if selective vectorization is implemented.

---

## Related Documentation

- [SEARCH_METHODS.md](SEARCH_METHODS.md) - Comparison of search strategies across the system
- [QUERY_FLOW.md](QUERY_FLOW.md) - How queries are routed and processed
- [ARCHITECTURE.md](ARCHITECTURE.md) - Overall system architecture
- Source implementation: `src/rag/review_retriever.py`
 