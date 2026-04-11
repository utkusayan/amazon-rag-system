# Amazon RAG System - Architecture Documentation

**Last Updated:** December 2025

## Table of Contents
1. [High-Level System Architecture](#high-level-system-architecture)
2. [Simplified Flow Diagram](#simplified-flow-diagram)
3. [Component Connections](#component-connections)
4. [Search Methods](#search-methods-diagram)
5. [Query Type Routing](#query-type-flow-diagram)
6. [Multi-Intent Handling](#multi-intent-flow-diagram)
7. [Context-Aware Follow-up](#context-aware-follow-up-flow)
8. [Database Schema](#database-schema-diagram)
9. [Complete Query Example](#complete-query-example)

---

## High-Level System Architecture

```
+==============================================================================+
|                    AMAZON RAG CHATBOT SYSTEM ARCHITECTURE                     |
+==============================================================================+
|                                                                               |
|   +---------------------------------------------------------------------+    |
|   |                         USER INTERFACE                               |    |
|   |                       scripts/chatbot.py                             |    |
|   |  - CLI Interface  - Pagination  - History  - Progress Spinner        |    |
|   +---------------------------------------------------------------------+    |
|                                    |                                          |
|                                    v                                          |
|   +---------------------------------------------------------------------+    |
|   |                   LLM-BASED QUERY ROUTER (Hybrid)                    |    |
|   |              src/rag/query_router_llm.py + llm_client.py             |    |
|   |                                                                      |    |
|   |   +-------------------------------------------------------------+   |    |
|   |   | FAST PATH (Rule-based)     | LLM PATH (gpt-4o-mini)         |   |    |
|   |   | greeting, thanks, goodbye  | Complex/ambiguous queries      |   |    |
|   |   | recency, review_quality    | Context-aware classification   |   |    |
|   |   | comparison (vs/compare)    | Multi-intent detection         |   |    |
|   |   +-------------------------------------------------------------+   |    |
|   |                                                                      |    |
|   |   13 Query Types: greeting | thanks | goodbye | chitchat | faq |    |    |
|   |   product | experience | comparison | creative | review_quality |   |    |
|   |   recency | follow_up | out_of_scope | ambiguous                    |    |
|   |                                                                      |    |
|   |   Features: Context-Aware | Multi-Intent | Pronoun Resolution       |    |
|   |   Accuracy: 97.8% (Hybrid) | 94.4% (LLM-only) | 64.4% (Rule-only)   |    |
|   +---------------------------------------------------------------------+    |
|                                    |                                          |
|          +-------------------------+-------------------------+                |
|          v                         v                         v                |
|   +-------------+         +-------------+          +-------------+           |
|   |  GREETING   |         |     FAQ     |          |   SEARCH    |           |
|   |   THANKS    |         |   HANDLER   |          |    FLOW     |           |
|   |  +MULTI-INT |         |             |          |             |           |
|   | (prefix add)|         |LLM-powered  |          |Product/Exp/ |           |
|   +-------------+         +-------------+          |Comp/Follow  |           |
|                                                    +-------------+           |
|                                                           |                   |
|                           +-------------------------------+----------+       |
|                           v                               v          v       |
|   +-------------------------------+    +------------------------------+     |
|   |      PRODUCT SEARCH           |    |     REVIEW RETRIEVER         |     |
|   |   src/rag/product_search.py   |    |  src/rag/review_retriever.py |     |
|   |                               |    |                              |     |
|   |  +---------+   +---------+   |    |  +-------------------------+ |     |
|   |  |  BM25   | + | VECTOR  |   |    |  |   BM25 KEYWORD SEARCH   | |     |
|   |  |Keyword  |   |Semantic |   |    |  |   (No Vectorization)    | |     |
|   |  +----+----+   +----+----+   |    |  +-------------------------+ |     |
|   |       |             |        |    |                              |     |
|   |       +------+------+        |    |  - Aspect Search (comfort)   |     |
|   |              v               |    |  - Experience Search         |     |
|   |     +-------------+          |    |  - Top Reviews by Helpful    |     |
|   |     |  RRF FUSION |          |    +------------------------------+     |
|   |     | score=1/(k+rank)       |                    |                     |
|   |     +-------------+          |                    |                     |
|   +-------------------------------+                    |                     |
|                  |                                     |                     |
|                  +------------------+------------------+                     |
|                                     v                                         |
|   +---------------------------------------------------------------------+    |
|   |                         WEAVIATE DATABASE                            |    |
|   |                         (Vector Database)                            |    |
|   |                                                                      |    |
|   |   +-------------------------+   +-----------------------------+     |    |
|   |   |   AmazonProducts        |   |     AmazonReviews            |     |    |
|   |   |   -----------------     |   |     -----------------        |     |    |
|   |   |   - 50K products        |   |     - Matching reviews       |     |    |
|   |   |   - OpenAI Vectorized   |   |     - BM25 Index Only        |     |    |
|   |   |   - BM25 + HNSW Index   |   |     - No Vectorization       |     |    |
|   |   +-------------------------+   +-----------------------------+     |    |
|   +---------------------------------------------------------------------+    |
|                                     |                                         |
|                                     v                                         |
|   +---------------------------------------------------------------------+    |
|   |                      CONTEXT GENERATOR                               |    |
|   |                  src/rag/context_generator.py                        |    |
|   |                                                                      |    |
|   |   Products + Reviews  -->  Formatted Context String (max 500 tokens) |    |
|   +---------------------------------------------------------------------+    |
|                                     |                                         |
|                                     v                                         |
|   +---------------------------------------------------------------------+    |
|   |                          LLM LAYER                                   |    |
|   |            src/llm/llm_client.py + prompt_templates.py               |    |
|   |                                                                      |    |
|   |   +-----------------+      +---------------------------------+      |    |
|   |   |  PROMPT BUILDER |  --> |         OPENAI API              |      |    |
|   |   |                 |      |                                 |      |    |
|   |   | - System Prompt |      |  gpt-4o-mini (all queries)      |      |    |
|   |   | - User Context  |      |  Best cost/quality balance      |      |    |
|   |   | - History       |      |                                 |      |    |
|   |   +-----------------+      +---------------------------------+      |    |
|   +---------------------------------------------------------------------+    |
|                                     |                                         |
|                                     v                                         |
|   +---------------------------------------------------------------------+    |
|   |                      NATURAL LANGUAGE RESPONSE                       |    |
|   |                                                                      |    |
|   |   "Based on customer reviews, I recommend the Nike Air Max for      |    |
|   |    comfort. Customers praise the cushioning and arch support..."    |    |
|   +---------------------------------------------------------------------+    |
|                                                                               |
+==============================================================================+
```

---

## Simplified Flow Diagram

```
                    +-------------------------------+
                    |         USER QUERY            |
                    |  "Hi! Find comfortable shoes" |
                    +---------------+---------------+
                                    |
                                    v
                    +-------------------------------+
                    |    LLM-BASED QUERY ROUTER     |
                    |   (Hybrid: Rules + LLM)       |
                    |                               |
                    |  - Fast path for patterns     |
                    |  - LLM for complex queries    |
                    |  - Context-aware classification
                    |  - Multi-intent detection     |
                    +---------------+---------------+
                                    |
            +-----------------------+-----------------------+
            |                       |                       |
            v                       v                       v
    +---------------+      +---------------+      +---------------+
    |   GREETING    |      |      FAQ      |      |    SEARCH     |
    |   /THANKS     |      |               |      |               |
    |  +Multi-Intent|      |  LLM-powered  |      | Product/Exp/  |
    |  (add prefix) |      |  responses    |      | Compare/Follow|
    +---------------+      +---------------+      +-------+-------+
                                                          |
                           +------------------------------+------------------------------+
                           |                              |                              |
                           v                              v                              v
                   +---------------+             +---------------+             +---------------+
                   |   PRODUCT     |             |  EXPERIENCE   |             |  FOLLOW-UP    |
                   |   SEARCH      |             |   SEARCH      |             |  (Context)    |
                   |               |             |               |             |               |
                   |  RRF Hybrid   |             | Review-First  |             | Resolves      |
                   |  + Filters    |             | + Aspect      |             | "they/it/more"|
                   +-------+-------+             +-------+-------+             +-------+-------+
                           |                              |                              |
                           +------------------------------+------------------------------+
                                                          |
                                                          v
                                          +---------------------------+
                                          |    WEAVIATE DATABASE      |
                                          |  Products + Reviews       |
                                          +-------------+-------------+
                                                        |
                                                        v
                                          +---------------------------+
                                          |   CONTEXT GENERATOR       |
                                          |  Build LLM-ready context  |
                                          +-------------+-------------+
                                                        |
                                                        v
                                          +---------------------------+
                                          |      OPENAI LLM           |
                                          |  Generate response        |
                                          +-------------+-------------+
                                                        |
                                                        v
                                          +---------------------------+
                                          |   FORMATTED RESPONSE      |
                                          |  "Hello! Here are..."     |
                                          |  (greeting + main content)|
                                          +---------------------------+
```

---

## Component Connections

```
+-----------------------------------------------------------------------------+
|                           COMPONENT MAP                                      |
+-----------------------------------------------------------------------------+
|                                                                              |
|  config/config.py ----------------------------------------------------------+
|       |                                                                    | |
|       |  Provides settings to ALL components                               | |
|       |                                                                    | |
|       +--> WEAVIATE_CONFIG --> src/weaviate_setup/connection.py           | |
|       +--> SEARCH_CONFIG ----> src/rag/product_search.py                  | |
|       +--> RAG_CONFIG -------> src/rag/rag_system.py                      | |
|       +--> LLM_CONFIG -------> src/llm/llm_client.py                      | |
|       +--> CHATBOT_CONFIG ---> scripts/chatbot.py                         | |
|                                                                            | |
+----------------------------------------------------------------------------+ |
|                                                                            | |
|  scripts/chatbot.py                                                        | |
|       |                                                                    | |
|       +--> src/rag/rag_system.py (RAGSystemWithLLM)                       | |
|       |         |                                                          | |
|       |         +--> src/rag/query_router_llm.py (Hybrid Router)          | |
|       |         |         |                                                | |
|       |         |         +--> src/llm/llm_client.py (classify_query)     | |
|       |         |                   |                                      | |
|       |         |                   +--> src/llm/prompt_templates.py      | |
|       |         |                                                          | |
|       |         +--> src/rag/product_search.py                            | |
|       |         +--> src/rag/review_retriever.py                          | |
|       |         +--> src/rag/context_generator.py                         | |
|       |         +--> (query_router.py - legacy, kept for compatibility)   | |
|       |                                                                    | |
|       +--> src/weaviate_setup/connection.py                               | |
|                                                                            | |
+----------------------------------------------------------------------------+ |
|                                                                            | |
|  HYBRID CLASSIFICATION FLOW:                                               | |
|                                                                            | |
|  User Query --> query_router_llm.py                                       | |
|                     |                                                      | |
|                     +--> Fast Path: greeting, thanks, goodbye              | |
|                     |   (Rule-based pattern matching)                      | |
|                     |                                                      | |
|                     +--> Fast Path: recency, review_quality, comparison   | |
|                     |   (Keyword-based pattern matching)                   | |
|                     |                                                      | |
|                     +--> LLM Path: complex/ambiguous queries              | |
|                           |                                                | |
|                           +--> llm_client.py.classify_query()             | |
|                                    |                                       | |
|                                    +--> prompt_templates.py               | |
|                                         (query_classification prompt)      | |
|                                                                            | |
|  Output: {                                                                 | |
|    query_type: "product",       // Primary intent                         | |
|    secondary_intent: "greeting", // Multi-intent (optional)               | |
|    confidence: 0.95,                                                      | |
|    refers_to_previous: true,    // Context-aware                          | |
|    resolved_query: "Find Adidas running shoes under $80",                 | |
|    continuation_context: {...}                                            | |
|  }                                                                         | |
|                                                                            | |
+-----------------------------------------------------------------------------+
```

---

## Search Methods Diagram

```
+-----------------------------------------------------------------------------+
|                    HYBRID SEARCH: RRF (Reciprocal Rank Fusion)              |
+-----------------------------------------------------------------------------+
|                                                                              |
|   Query: "comfortable running shoes"                                         |
|                                                                              |
|   +---------------------------------------------------------------------+   |
|   |                         STEP 1: PARALLEL SEARCH                      |   |
|   |                                                                      |   |
|   |    +---------------------+         +---------------------+          |   |
|   |    |    BM25 SEARCH      |         |   VECTOR SEARCH     |          |   |
|   |    |    (Keyword)        |         |   (Semantic)        |          |   |
|   |    |                     |         |                     |          |   |
|   |    | Matches exact       |         | Matches meaning     |          |   |
|   |    | words: "running"    |         | "athletic footwear" |          |   |
|   |    | "shoes"             |         | "jogging sneakers"  |          |   |
|   |    |                     |         |                     |          |   |
|   |    | Returns: 100 docs   |         | Returns: 100 docs   |          |   |
|   |    | with BM25 scores    |         | with cosine scores  |          |   |
|   |    +----------+----------+         +----------+----------+          |   |
|   |               |                                |                     |   |
|   +---------------+--------------------------------+---------------------+   |
|                   |                                |                         |
|                   +----------------+---------------+                         |
|                                    |                                         |
|   +--------------------------------v------------------------------------+   |
|   |                         STEP 2: RRF FUSION                           |   |
|   |                                                                      |   |
|   |                    RRF Score Formula:                                |   |
|   |                                                                      |   |
|   |                              1                                       |   |
|   |         Score(d) = SUM  -----------                                  |   |
|   |                        k + rank(d)                                   |   |
|   |                                                                      |   |
|   |    Where:                                                            |   |
|   |    - k = 60 (constant, prevents high ranks from dominating)          |   |
|   |    - rank(d) = position in each result list                          |   |
|   |                                                                      |   |
|   |    Example:                                                          |   |
|   |    - Doc A: BM25 rank=1, Vector rank=5                               |   |
|   |      Score = 1/(60+1) + 1/(60+5) = 0.0164 + 0.0154 = 0.0318         |   |
|   |                                                                      |   |
|   |    - Doc B: BM25 rank=10, Vector rank=2                              |   |
|   |      Score = 1/(60+10) + 1/(60+2) = 0.0143 + 0.0161 = 0.0304        |   |
|   |                                                                      |   |
|   |    Result: Doc A ranks higher (appears in both, strong in BM25)      |   |
|   |                                                                      |   |
|   +--------------------------------+------------------------------------+   |
|                                    |                                         |
|                                    v                                         |
|   +---------------------------------------------------------------------+   |
|   |                         STEP 3: FINAL RESULTS                        |   |
|   |                                                                      |   |
|   |    Top 10 products sorted by combined RRF score                      |   |
|   |                                                                      |   |
|   |    Benefits:                                                         |   |
|   |    [+] Finds exact keyword matches (BM25)                            |   |
|   |    [+] Finds semantic similar items (Vector)                         |   |
|   |    [+] Robust - works even if one method fails                       |   |
|   |    [+] No tuning needed - k=60 works for most cases                  |   |
|   |                                                                      |   |
|   +---------------------------------------------------------------------+   |
|                                                                              |
+-----------------------------------------------------------------------------+
```

---

## Query Type Flow Diagram

```
+-----------------------------------------------------------------------------+
|                    LLM-BASED QUERY TYPE ROUTING (13 Types)                   |
+-----------------------------------------------------------------------------+
|                                                                              |
|                         +-----------------+                                  |
|                         |   USER QUERY    |                                  |
|                         +--------+--------+                                  |
|                                  |                                           |
|                                  v                                           |
|         +------------------------------------------------------------+      |
|         |              HYBRID QUERY ROUTER                            |      |
|         |         src/rag/query_router_llm.py                         |      |
|         |                                                             |      |
|         |  +------------------------+  +-------------------------+   |      |
|         |  | FAST PATH (Rule-based) |  | LLM PATH (gpt-4o-mini)  |   |      |
|         |  |                        |  |                         |   |      |
|         |  | Pattern matching:      |  | GPT-4o-mini classify:   |   |      |
|         |  | - "hello" -> greeting  |  | - product queries       |   |      |
|         |  | - "thanks" -> thanks   |  | - experience queries    |   |      |
|         |  | - "bye" -> goodbye     |  | - creative queries      |   |      |
|         |  | - "vs" -> comparison   |  | - follow-up detection   |   |      |
|         |  | - "recent" -> recency  |  | - multi-intent detect   |   |      |
|         |  | - "top rated" -> qual  |  | - out_of_scope detect   |   |      |
|         |  +------------------------+  +-------------------------+   |      |
|         |                                                             |      |
|         |  Accuracy: 97.8% Hybrid | 94.4% LLM-only | 64.4% Rules     |      |
|         +------------------------------------------------------------+      |
|                                  |                                           |
|    +-----------------------------+-----------------------------+            |
|    |                             |                             |            |
|    v                             v                             v            |
| +--------------+          +--------------+           +--------------+       |
| | SIMPLE TYPES |          |  FAQ TYPE    |           | SEARCH TYPES |       |
| |              |          |              |           |              |       |
| | - greeting   |          | - Return     |           | - product    |       |
| | - thanks     |          | - Shipping   |           | - experience |       |
| | - goodbye    |          | - Tracking   |           | - comparison |       |
| | - chitchat   |          | - Payment    |           | - creative   |       |
| | - ambiguous  |          |              |           | - review_qual|       |
| | - out_of_scope          |              |           | - recency    |       |
| |              |          |              |           | - follow_up  |       |
| | Static/LLM   |          | LLM-powered  |           |              |       |
| | responses    |          | responses    |           | DB Search    |       |
| +--------------+          +--------------+           +------+-------+       |
|                                                              |               |
|                                                              v               |
|                              +----------------------------------------+     |
|                              |       CONTEXT-AWARE FEATURES           |     |
|                              |                                        |     |
|                              | - Pronoun Resolution                   |     |
|                              |   "they" -> last mentioned products    |     |
|                              |                                        |     |
|                              | - Filter Continuation                  |     |
|                              |   $80 price limit carries forward      |     |
|                              |                                        |     |
|                              | - Multi-Intent Detection               |     |
|                              |   "Hi! Find shoes" -> greeting+product |     |
|                              |                                        |     |
|                              | - Resolved Query Generation            |     |
|                              |   "What about Adidas?" ->              |     |
|                              |   "Find Adidas running shoes <$80"     |     |
|                              +----------------------------------------+     |
|                                                                              |
+-----------------------------------------------------------------------------+
```

---

## Query Types Reference

| Type | Description | Example | Handler |
|------|-------------|---------|---------|
| greeting | User greeting | "Hi", "Hello", "Howdy" | Static response |
| thanks | Thank you message | "Thanks!", "Thank you" | Static response |
| goodbye | Farewell message | "Bye", "See you" | Static response |
| chitchat | Non-product chat | "How are you?", "Nice weather" | LLM response |
| faq | General questions | "Return policy?", "Shipping?" | LLM response |
| product | Product search | "Find running shoes" | RRF Search |
| experience | Review-based (includes aspect) | "Are these comfortable?", "How's the fit?" | Review Search |
| comparison | Compare products | "Nike vs Adidas", "Which is better?" | Comparison Handler |
| creative | Style/outfit queries | "Outfit for wedding" | Creative Handler |
| review_quality | Top/helpful reviews | "Best reviewed shoes" | Review Quality Search |
| recency | Recent reviews | "Latest reviews", "New buyer feedback" | Recency Search |
| follow_up | Context-dependent | "What about Adidas?", "Are they durable?" | Context Resolution |
| out_of_scope | Non-fashion products | "Find laptops", "Buy electronics" | Polite decline |
| ambiguous | Unclear queries | "thing", "stuff" | Clarification request |

---

## Multi-Intent Flow Diagram

```
+-----------------------------------------------------------------------------+
|                         MULTI-INTENT QUERY HANDLING                          |
+-----------------------------------------------------------------------------+
|                                                                              |
|   User: "Hi! Can you find comfortable running shoes under $80?"              |
|                                                                              |
|   +--------------------------------------------------------------------+    |
|   |                    LLM CLASSIFICATION OUTPUT                        |    |
|   |                                                                     |    |
|   |   {                                                                 |    |
|   |     "query_type": "product",         <-- PRIMARY intent             |    |
|   |     "secondary_intent": "greeting",  <-- SECONDARY intent           |    |
|   |     "confidence": 0.95,                                             |    |
|   |     "refers_to_previous": false,                                    |    |
|   |     "resolved_query": "Find comfortable running shoes under $80"   |    |
|   |   }                                                                 |    |
|   +--------------------------------------------------------------------+    |
|                                  |                                           |
|                                  v                                           |
|   +--------------------------------------------------------------------+    |
|   |                    RESPONSE GENERATION                              |    |
|   |                                                                     |    |
|   |   1. Generate greeting prefix: "Hello! "                           |    |
|   |   2. Execute product search (RRF hybrid)                           |    |
|   |   3. Build context with products + reviews                         |    |
|   |   4. Generate LLM response                                          |    |
|   |   5. Prepend greeting prefix to response                           |    |
|   +--------------------------------------------------------------------+    |
|                                  |                                           |
|                                  v                                           |
|   +--------------------------------------------------------------------+    |
|   |                    FINAL RESPONSE                                   |    |
|   |                                                                     |    |
|   |   "Hello! Here are some comfortable running shoes under $80:       |    |
|   |                                                                     |    |
|   |    1. Nike Air Max 270 - $79.99 (4.5 stars)                        |    |
|   |       Customers love the cushioning and arch support...             |    |
|   |                                                                     |    |
|   |    2. Adidas Ultraboost - $74.99 (4.3 stars)                       |    |
|   |       Great for comfort with responsive Boost foam..."              |    |
|   |                                                                     |    |
|   |    ^ greeting prefix + main response                               |    |
|   +--------------------------------------------------------------------+    |
|                                                                              |
+-----------------------------------------------------------------------------+
```

---

## Context-Aware Follow-up Flow

```
+-----------------------------------------------------------------------------+
|                    CONTEXT-AWARE FOLLOW-UP HANDLING                          |
+-----------------------------------------------------------------------------+
|                                                                              |
|   TURN 1: "Find Nike running shoes under $80"                                |
|   -------------------------------------------                                |
|   Response: "Here are Nike running shoes under $80..."                       |
|   History: [user: "Find Nike...", assistant: "Here are..."]                  |
|                                                                              |
|   TURN 2: "What about Adidas?"                                               |
|   -------------------------------------------                                |
|                                  |                                           |
|                                  v                                           |
|   +--------------------------------------------------------------------+    |
|   |                    LLM CLASSIFICATION                               |    |
|   |                                                                     |    |
|   |   Input:                                                            |    |
|   |     query: "What about Adidas?"                                     |    |
|   |     history: [{user: "Find Nike..."}, {assistant: "Here are..."}]   |    |
|   |                                                                     |    |
|   |   Output:                                                           |    |
|   |     query_type: "follow_up"                                         |    |
|   |     refers_to_previous: true                                        |    |
|   |     resolved_query: "Find Adidas running shoes under $80"           |    |
|   |     continuation_context: {                                         |    |
|   |       product_category: "shoes",                                    |    |
|   |       price_range: {max: 80},                                       |    |
|   |       brand_focus: "Adidas"                                         |    |
|   |     }                                                               |    |
|   +--------------------------------------------------------------------+    |
|                                  |                                           |
|                                  v                                           |
|   Search uses RESOLVED query: "Find Adidas running shoes under $80"          |
|   Response: "Here are Adidas running shoes under $80..."                     |
|                                                                              |
|   TURN 3: "Are they comfortable?"                                            |
|   -------------------------------                                            |
|   resolved_query: "Are Adidas running shoes comfortable?"                    |
|   query_type: "experience"                                                   |
|   refers_to_previous: true                                                   |
|                                                                              |
+-----------------------------------------------------------------------------+
```

---

## Database Schema Diagram

```
+-----------------------------------------------------------------------------+
|                         WEAVIATE DATABASE SCHEMA                             |
+-----------------------------------------------------------------------------+
|                                                                              |
|   +---------------------------------------------------------------------+   |
|   |                      AmazonProducts                                  |   |
|   |                      ==============                                  |   |
|   +---------------------------------------------------------------------+   |
|   |                                                                      |   |
|   |   +-----------------+----------+------------+--------------------+  |   |
|   |   | Property        | Type     | Vectorized | Purpose            |  |   |
|   |   +-----------------+----------+------------+--------------------+  |   |
|   |   | parent_asin     | TEXT     |     No     | Primary key        |  |   |
|   |   | title           | TEXT     |    Yes     | Semantic search    |  |   |
|   |   | price           | NUMBER   |     -      | Filter/sort        |  |   |
|   |   | average_rating  | NUMBER   |     -      | Filter/sort        |  |   |
|   |   | rating_number   | NUMBER   |     -      | Display            |  |   |
|   |   | main_category   | TEXT     |     No     | Category filter    |  |   |
|   |   | store           | TEXT     |     No     | Brand filter       |  |   |
|   |   | features        | TEXT     |    Yes     | Semantic search    |  |   |
|   |   | description     | TEXT     |    Yes     | Semantic search    |  |   |
|   |   | details         | TEXT     |     No     | JSON metadata      |  |   |
|   |   +-----------------+----------+------------+--------------------+  |   |
|   |                                                                      |   |
|   |   Vectorizer: text2vec-openai (text-embedding-3-small)              |   |
|   |   Index: HNSW (Hierarchical Navigable Small World) + BM25           |   |
|   |   Distance: Cosine                                                   |   |
|   |   Count: ~50,000 products                                           |   |
|   |                                                                      |   |
|   +---------------------------------------------------------------------+   |
|                                                                              |
|                              |                                               |
|                              | parent_asin (foreign key)                     |
|                              v                                               |
|                                                                              |
|   +---------------------------------------------------------------------+   |
|   |                       AmazonReviews                                  |   |
|   |                       =============                                  |   |
|   +---------------------------------------------------------------------+   |
|   |                                                                      |   |
|   |   +-----------------+----------+------------+--------------------+  |   |
|   |   | Property        | Type     | Vectorized | Purpose            |  |   |
|   |   +-----------------+----------+------------+--------------------+  |   |
|   |   | parent_asin     | TEXT     |     No     | Product link       |  |   |
|   |   | asin            | TEXT     |     No     | Variant ID         |  |   |
|   |   | user_id         | TEXT     |     No     | User tracking      |  |   |
|   |   | rating          | NUMBER   |     -      | Filter/sort        |  |   |
|   |   | title           | TEXT     |     No     | BM25 search        |  |   |
|   |   | text            | TEXT     |     No     | BM25 search        |  |   |
|   |   | verified_purchase| BOOL    |     -      | Filter             |  |   |
|   |   | helpful_vote    | NUMBER   |     -      | Sort by helpful    |  |   |
|   |   | timestamp       | NUMBER   |     -      | Sort by date       |  |   |
|   |   +-----------------+----------+------------+--------------------+  |   |
|   |                                                                      |   |
|   |   Vectorizer: NONE (BM25 keyword search only)                       |   |
|   |   Index: BM25 only                                                   |   |
|   |   Reason: Cost savings (reviews would be expensive to vectorize)    |   |
|   |   Count: Reviews matching sampled products                          |   |
|   |                                                                      |   |
|   +---------------------------------------------------------------------+   |
|                                                                              |
+-----------------------------------------------------------------------------+
```

---

## Complete Query Example

```
+-----------------------------------------------------------------------------+
|    EXAMPLE: "Hi! Find comfortable running shoes under $80" (Multi-Intent)    |
+-----------------------------------------------------------------------------+
|                                                                              |
|  STEP 1: USER INPUT                                                          |
|  ==================                                                          |
|  User types: "Hi! Find comfortable running shoes under $80"                  |
|                                                                              |
|  STEP 2: HYBRID QUERY CLASSIFICATION (query_router_llm.py)                   |
|  =========================================================                   |
|  +---------------------------------------------------------------------+    |
|  | Fast path check: "Hi!" detected -> but has more content -> use LLM  |    |
|  |                                                                      |    |
|  | LLM Classification (gpt-4o-mini):                                    |    |
|  |   query_type: "product"          <-- PRIMARY intent                  |    |
|  |   secondary_intent: "greeting"   <-- SECONDARY intent (multi-intent) |    |
|  |   confidence: 0.95                                                   |    |
|  |   refers_to_previous: false      <-- No conversation history         |    |
|  |   resolved_query: "Find comfortable running shoes under $80"         |    |
|  |   continuation_context: {price_range: {max: 80}, aspect: "comfort"}  |    |
|  |                                                                      |    |
|  | Greeting prefix generated: "Hello! "                                 |    |
|  +---------------------------------------------------------------------+    |
|                                                                              |
|  STEP 3: PRODUCT SEARCH (product_search.py)                                  |
|  ==========================================                                  |
|  +---------------------------------------------------------------------+    |
|  | rrf_search_products() with max_price=80.0                           |    |
|  |                                                                      |    |
|  | BM25 Search:                                                         |    |
|  |   Query: "comfortable running shoes"                                 |    |
|  |   Results: 100 products with BM25 scores                             |    |
|  |                                                                      |    |
|  | Vector Search:                                                       |    |
|  |   Embedding: OpenAI text-embedding-3-small                           |    |
|  |   Results: 100 products with cosine similarity                       |    |
|  |                                                                      |    |
|  | RRF Fusion:                                                          |    |
|  |   k=60, combine rankings                                             |    |
|  |   Final: Top 10 products                                             |    |
|  |                                                                      |    |
|  | Price Filter:                                                        |    |
|  |   Keep only products with price <= $80                               |    |
|  +---------------------------------------------------------------------+    |
|                                                                              |
|  STEP 4: REVIEW RETRIEVAL (review_retriever.py)                              |
|  ==============================================                              |
|  +---------------------------------------------------------------------+    |
|  | For each of top 3 products:                                          |    |
|  |   get_top_reviews(parent_asin, limit=5, verified_only=True)         |    |
|  |                                                                      |    |
|  | Sort by: helpful_vote DESC -> rating DESC -> timestamp DESC          |    |
|  |                                                                      |    |
|  | Result: 15 reviews total (5 per product)                             |    |
|  +---------------------------------------------------------------------+    |
|                                                                              |
|  STEP 5: CONTEXT GENERATION (context_generator.py)                           |
|  =================================================                           |
|  +---------------------------------------------------------------------+    |
|  | combine_context(products, reviews_by_product)                        |    |
|  |                                                                      |    |
|  | Output:                                                              |    |
|  | === Product 1: Nike Air Max 270 ===                                  |    |
|  | Price: $79.99 | Rating: 4.5/5                                        |    |
|  | Features: Lightweight, Air cushioning, Breathable mesh...            |    |
|  | Review 1: "Super comfortable for running!" - 4.8 stars               |    |
|  | Review 2: "Great arch support" - 4.5 stars                           |    |
|  | ...                                                                  |    |
|  |                                                                      |    |
|  | Token count: ~450 tokens                                             |    |
|  +---------------------------------------------------------------------+    |
|                                                                              |
|  STEP 6: LLM RESPONSE (llm_client.py + prompt_templates.py)                  |
|  ==========================================================                  |
|  +---------------------------------------------------------------------+    |
|  | System Prompt:                                                       |    |
|  | "You are an expert shopping assistant for Amazon Clothing..."        |    |
|  |                                                                      |    |
|  | User Prompt:                                                         |    |
|  | "[CONTEXT]\n\nUser Query: Find comfortable running shoes under $80" |    |
|  |                                                                      |    |
|  | API Call:                                                            |    |
|  |   Model: gpt-4o-mini                                                 |    |
|  |   Temperature: 0.7                                                   |    |
|  |   Max tokens: 500                                                    |    |
|  +---------------------------------------------------------------------+    |
|                                                                              |
|  STEP 7: MULTI-INTENT RESPONSE ASSEMBLY                                      |
|  ======================================                                      |
|  +---------------------------------------------------------------------+    |
|  | response = greeting_prefix + llm_response                           |    |
|  |                                                                      |    |
|  | greeting_prefix: "Hello! "                                           |    |
|  | llm_response: "Based on customer reviews, I recommend..."            |    |
|  |                                                                      |    |
|  | final_response: "Hello! Based on customer reviews..."                |    |
|  +---------------------------------------------------------------------+    |
|                                                                              |
|  STEP 8: DISPLAY (chatbot.py)                                                |
|  ============================                                                |
|  +---------------------------------------------------------------------+    |
|  |                                                                      |    |
|  | Assistant:                                                           |    |
|  |                                                                      |    |
|  | Hello! Based on customer reviews and your budget, I recommend:       |    |
|  |   ^ greeting prefix (multi-intent)                                   |    |
|  |                                                                      |    |
|  | 1. Nike Air Max 270 - $79.99 (4.5 stars)                            |    |
|  |    Customers love the cushioning and arch support. One reviewer      |    |
|  |    said: "Super comfortable for long runs!"                          |    |
|  |                                                                      |    |
|  | 2. Adidas Ultraboost - $74.99 (4.3 stars)                           |    |
|  |    Great for comfort with responsive Boost foam.                     |    |
|  |                                                                      |    |
|  | 3. New Balance Fresh Foam - $69.99 (4.4 stars)                      |    |
|  |    Excellent value with plush cushioning.                            |    |
|  |                                                                      |    |
|  | [Tokens used: 387 | Search time: 1.2s]                               |    |
|  |                                                                      |    |
|  +---------------------------------------------------------------------+    |
|                                                                              |
+-----------------------------------------------------------------------------+
```

---

## Performance Metrics

### Query Classification Accuracy (Benchmark: 90 queries)

| Method | Accuracy | Precision | Recall | F1-Score | Avg Time |
|--------|----------|-----------|--------|----------|----------|
| Rule-based | 64.4% | 0.684 | 0.622 | 0.615 | 1.7ms |
| LLM-only | 94.4% | 0.897 | 0.850 | 0.861 | ~1000ms |
| **Hybrid** | **97.8%** | 0.909 | 0.904 | 0.906 | ~2000ms |

### Per-Class Accuracy (Hybrid Method)

| Query Type | Accuracy | Method Used |
|------------|----------|-------------|
| greeting | 100% | Rule-based |
| thanks | 100% | Rule-based |
| goodbye | 100% | Rule-based |
| recency | 100% | Rule-based |
| review_quality | 100% | Rule-based |
| comparison | 100% | Rule-based |
| experience | 100% | LLM |
| product | 100% | LLM |
| creative | 100% | LLM |
| faq | 100% | LLM |
| out_of_scope | 100% | LLM |

### Hybrid Method Breakdown

- Rule-based (fast path): 41.1% of queries
- LLM classification: 58.9% of queries

---

## File Structure

```
project_of_school/
|
+-- config/
|   +-- config.py              # Central configuration
|
+-- src/
|   +-- rag/
|   |   +-- query_router_llm.py    # Hybrid query router (main)
|   |   +-- query_router.py        # Legacy rule-based router
|   |   +-- rag_system.py          # Main RAG orchestrator
|   |   +-- product_search.py      # RRF hybrid search
|   |   +-- review_retriever.py    # Review BM25 search
|   |   +-- context_generator.py   # Context formatting
|   |   +-- constants.py           # Query type constants
|   |
|   +-- llm/
|   |   +-- llm_client.py          # OpenAI API client
|   |   +-- prompt_templates.py    # All prompt templates
|   |
|   +-- weaviate_setup/
|       +-- connection.py          # Database connection
|       +-- schema.py              # Schema definitions
|
+-- scripts/
|   +-- chatbot.py                 # Main CLI interface
|   +-- thesis_comparison.py       # Benchmark runner
|
+-- data/
|   +-- benchmark_dataset.json     # Test queries
|   +-- classification_comparison.csv
|   +-- classification_per_class.csv
|
+-- docs/
    +-- ARCHITECTURE.md            # This file
    +-- QUERY_FLOW.md
    +-- SEARCH_METHODS.md
```

---

## Technologies Used

| Component | Technology | Purpose |
|-----------|------------|---------|
| Vector Database | Weaviate | Product/review storage and search |
| Embedding Model | OpenAI text-embedding-3-small | Product vectorization |
| LLM | GPT-4o-mini | Classification and response generation |
| Search | BM25 + HNSW + RRF | Hybrid keyword/semantic search |
| Language | Python 3.11 | Application code |
| Container | Docker | Weaviate deployment |

---

## References

- [Weaviate Documentation](https://weaviate.io/developers/weaviate)
- [OpenAI API Reference](https://platform.openai.com/docs/api-reference)
- [RRF Paper](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)
