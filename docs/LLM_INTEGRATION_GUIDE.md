# LLM Integration Guide

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Configuration](#configuration)
4. [Model Selection](#model-selection)
5. [Query Classification](#query-classification)
6. [Multi-Intent Detection](#multi-intent-detection)
7. [Context-Aware Classification](#context-aware-classification)
8. [Natural Language Responses](#natural-language-responses)
9. [Token Tracking and Cost Optimization](#token-tracking-and-cost-optimization)
10. [Testing](#testing)
11. [Usage Examples](#usage-examples)
12. [Troubleshooting](#troubleshooting)
13. [Performance Metrics](#performance-metrics)
14. [Security Best Practices](#security-best-practices)
15. [Future Enhancements](#future-enhancements)
16. [API Reference](#api-reference)
17. [Support](#support)
18. [References](#references)

---

## Overview

This guide covers the integration of Large Language Models (LLMs) into the Amazon Fashion RAG system. The system uses OpenAI's GPT-4o-mini for query classification and natural language response generation.

### Key Features

| Feature | Description |
|---------|-------------|
| Hybrid Query Classification | Pattern matching + LLM with 97.8% accuracy |
| Multi-Intent Detection | Handle greetings combined with product queries |
| Context-Aware Resolution | Follow-up query understanding |
| Natural Language Responses | Human-like product recommendations |
| Token Cost Tracking | Monitor and optimize API usage |

---

## Architecture

```
+------------------+     +-------------------+     +------------------+
|   User Query     | --> |  LLMQueryRouter   | --> |   RAGSystem      |
+------------------+     +-------------------+     +------------------+
                               |                          |
                               v                          v
                    +-------------------+       +------------------+
                    |   Pattern Match   |       | Weaviate Search  |
                    |   (Quick Path)    |       +------------------+
                    +-------------------+                |
                               |                         v
                               v               +------------------+
                    +-------------------+      | Context Builder  |
                    |   LLM Classifier  |      +------------------+
                    |   (GPT-4o-mini)   |               |
                    +-------------------+               v
                               |               +------------------+
                               v               | LLM Response     |
                    +-------------------+      | Generator        |
                    |  Classification   |      +------------------+
                    |  Result           |               |
                    +-------------------+               v
                                              +------------------+
                                              |  Final Response  |
                                              +------------------+
```

### Data Flow

| Step | Component | Description |
|------|-----------|-------------|
| 1 | LLMQueryRouter | Receives user query |
| 2 | Pattern Matcher | Quick patterns for common queries |
| 3 | Multi-Intent Detector | Checks for compound intents |
| 4 | LLM Classifier | GPT-4o-mini for complex queries |
| 5 | RAGSystem | Routes to appropriate handler |
| 6 | Weaviate | Retrieves products/reviews |
| 7 | LLM Response | Generates natural language output |

---

## Configuration

### Environment Variables

Create a `.env` file in the project root:

```bash
# OpenAI Configuration
OPENAI_API_KEY=sk-your-api-key-here

# Model Settings
LLM_MODEL=gpt-4o-mini
LLM_TEMPERATURE=0.7
LLM_MAX_TOKENS=500
LLM_TIMEOUT=30

# Weaviate (optional - has defaults)
WEAVIATE_HOST=localhost
WEAVIATE_PORT=8080
```

### Config File

Located at `config/config.py`:

```python
# LLM Settings
LLM_SETTINGS = {
    "model": os.getenv("LLM_MODEL", "gpt-4o-mini"),
    "temperature": float(os.getenv("LLM_TEMPERATURE", "0.7")),
    "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "500")),
    "timeout": int(os.getenv("LLM_TIMEOUT", "30")),
    "retry_attempts": 3,
    "retry_delay": 1.0
}

# Classification Settings
CLASSIFICATION_SETTINGS = {
    "use_llm": True,          # Enable LLM classification
    "confidence_threshold": 0.7,
    "fallback_to_heuristics": True,
    "cache_classifications": True
}
```

---

## Model Selection

### Supported Models

| Model | Best For | Cost | Speed |
|-------|----------|------|-------|
| gpt-4o-mini | Production (default) | Low | Fast |
| gpt-4o | High accuracy needs | Medium | Medium |
| gpt-4-turbo | Complex reasoning | High | Medium |
| gpt-3.5-turbo | Legacy support | Lowest | Fastest |

### Model Selection Guidelines

| Use Case | Recommended Model |
|----------|-------------------|
| General queries | gpt-4o-mini |
| Complex comparisons | gpt-4o |
| High accuracy critical | gpt-4-turbo |
| Cost-sensitive deployment | gpt-4o-mini |

### Changing Models

```python
from src.llm import LLMClient

# Default: GPT-4o-mini
client = LLMClient()

# Higher accuracy model
client = LLMClient(model="gpt-4o")

# Budget model (legacy)
client = LLMClient(model="gpt-3.5-turbo")
```

---

## Query Classification

The system uses a hybrid classification approach achieving **97.8% accuracy** on the benchmark dataset.

### Classification Types (13 Types)

| Type | Description | Example Query |
|------|-------------|---------------|
| `greeting` | Salutations and hellos | "Hello!", "Hey there" |
| `farewell` | Goodbye messages | "Bye!", "See you later" |
| `thanks` | Gratitude expressions | "Thank you!", "Thanks!" |
| `product_search` | General product discovery | "Show me running shoes" |
| `product_details` | Specific product info | "Tell me about Nike Air Max" |
| `experience` | User reviews and experiences | "How comfortable are these?" |
| `comparison` | Compare products | "Nike vs Adidas running shoes" |
| `recommendation` | Product suggestions | "What shoes for hiking?" |
| `availability` | Stock and sizing | "Is this in size 10?" |
| `price` | Cost inquiries | "How much are these boots?" |
| `recency` | Latest products | "Newest arrivals this month" |
| `review_quality` | Review statistics | "How many 5-star reviews?" |
| `faq` | Fashion/system questions | "How to clean leather shoes?" |

### Hybrid Classification Pipeline

```
Input Query
    |
    v
+------------------------+
| 1. Quick Pattern Match |  --> Greeting/Thanks/Farewell
+------------------------+      (regex-based, instant)
    |
    v
+------------------------+
| 2. Semantic Patterns   |  --> Recency/Review Quality/Comparison
+------------------------+      (keyword-based, fast)
    |
    v
+------------------------+
| 3. LLM Classification  |  --> All other types
+------------------------+      (GPT-4o-mini, ~1-2s)
    |
    v
+------------------------+
| 4. Fallback Heuristics |  --> Safety net
+------------------------+
```

### Classification Performance

| Method | Accuracy | Speed | Token Cost |
|--------|----------|-------|------------|
| Quick Pattern | 100% (for matched) | <1ms | 0 |
| Semantic Pattern | 100% (for matched) | <5ms | 0 |
| LLM Classification | 97.8% | 1-2s | ~200-400 |
| Fallback Heuristics | ~85% | <10ms | 0 |

---

## Multi-Intent Detection

The system detects queries that combine multiple intents, such as greetings with product searches.

### Supported Combinations

| Primary Intent | Secondary Intent | Example |
|----------------|------------------|---------|
| product_search | greeting | "Hi! Looking for red dresses" |
| recommendation | thanks | "Thanks! Any hiking boots?" |
| comparison | greeting | "Hello, Nike vs Adidas?" |

### Detection Logic

```
Input: "Hi there! Can you show me some running shoes?"
                    |
                    v
    +--------------------------------+
    | Greeting Detection             |
    | Pattern: /^(hi|hello|hey)/i    |
    | Result: greeting detected      |
    +--------------------------------+
                    |
                    v
    +--------------------------------+
    | Intent Extraction              |
    | Cleaned: "show me running..."  |
    | Primary: product_search        |
    +--------------------------------+
                    |
                    v
    +--------------------------------+
    | Multi-Intent Result            |
    | - query_type: product_search   |
    | - secondary_intent: greeting   |
    +--------------------------------+
```

### Response Handling

For multi-intent queries, responses include appropriate prefixes:

| Secondary Intent | Prefix Added |
|------------------|--------------|
| greeting | "Hello! " / "Hi there! " |
| thanks | "You're welcome! " |
| goodbye | "Goodbye! " |

---

## Context-Aware Classification

The system maintains conversation context to resolve follow-up queries.

### Follow-Up Resolution

```
User: "Show me Nike running shoes"
  --> query_type: product_search
  --> stores context: {brand: "Nike", category: "running shoes"}

User: "What about in red?"
  --> refers_to_previous: true
  --> resolved_query: "Nike running shoes in red"
  --> query_type: product_search
```

### Context Fields Tracked

| Field | Description | Example |
|-------|-------------|---------|
| brand | Last mentioned brand | "Nike" |
| category | Product category | "running shoes" |
| attributes | Color, size, style | ["red", "size 10"] |
| price_range | Mentioned budget | "under $100" |

### Implementation Details

```python
# Conversation history format
conversation_history = [
    {"role": "user", "content": "Show me Nike shoes"},
    {"role": "assistant", "content": "Here are Nike shoes..."},
    {"role": "user", "content": "Any in blue?"}  # Follow-up
]

# Classification result
{
    "query_type": "product_search",
    "refers_to_previous": True,
    "resolved_query": "Nike shoes in blue",
    "continuation_context": {
        "brand": "Nike",
        "category": "shoes",
        "new_attribute": "blue"
    }
}
```

---

## Natural Language Responses

The LLM generates contextual, helpful responses based on retrieved products and reviews.

### Response Generation Flow

```
+------------------+     +------------------+     +------------------+
| Retrieved Data   | --> | Prompt Building  | --> | LLM Generation   |
| - Products       |     | - System prompt  |     | - Temperature    |
| - Reviews        |     | - Context        |     | - Max tokens     |
+------------------+     +------------------+     +------------------+
                                                          |
                                                          v
                                                 +------------------+
                                                 | Natural Language |
                                                 | Response         |
                                                 +------------------+
```

### Response Examples

**Product Search Response:**

```
Query: "Looking for comfortable running shoes"

Response: "I found several highly-rated running shoes for you:

1. Nike Air Zoom Pegasus 38 - $120
   Rated 4.5/5 - Customers love the responsive cushioning and 
   breathable upper. Great for daily training runs.

2. Adidas Ultraboost 22 - $180
   Rated 4.7/5 - Premium comfort with Boost midsole technology.
   Ideal for long-distance running.

Would you like more details on any of these options?"
```

**Comparison Response:**

```
Query: "Compare Nike Pegasus and Adidas Ultraboost"

Response: "Here's a comparison of these popular running shoes:

| Feature | Nike Pegasus | Adidas Ultraboost |
|---------|--------------|-------------------|
| Price | $120 | $180 |
| Rating | 4.5/5 | 4.7/5 |
| Cushioning | Zoom Air | Boost |
| Best For | Daily training | Long distance |

Based on reviews, Pegasus offers better value while Ultraboost 
provides superior comfort for extended runs."
```

### Temperature Settings

| Query Type | Temperature | Reasoning |
|------------|-------------|-----------|
| product_search | 0.5 | Balanced creativity |
| comparison | 0.3 | Factual accuracy |
| recommendation | 0.7 | Creative suggestions |
| faq | 0.3 | Accurate information |
| greeting | 0.8 | Natural variation |

---

## Token Tracking and Cost Optimization

### Token Tracking Implementation

```python
# Every LLM call returns usage stats
result = llm_client.generate_response(prompt)

# Access token usage
tokens_used = result['usage']['total_tokens']
prompt_tokens = result['usage']['prompt_tokens']
completion_tokens = result['usage']['completion_tokens']
```

### Cost Estimates (GPT-4o-mini)

| Operation | Avg Tokens | Cost per 1K queries |
|-----------|------------|---------------------|
| Query Classification | ~250 | ~$0.04 |
| Product Response | ~600 | ~$0.09 |
| Comparison Response | ~800 | ~$0.12 |
| FAQ Response | ~400 | ~$0.06 |

**Pricing (as of 2024):**
- GPT-4o-mini: $0.15 / 1M input, $0.60 / 1M output

### Optimization Strategies

| Strategy | Token Savings | Implementation |
|----------|---------------|----------------|
| Compact Mode | ~30% | `use_compact_mode=True` |
| Result Limiting | ~20% | `max_products=3` |
| Review Limiting | ~15% | `max_reviews_per_product=2` |
| Classification Caching | ~40% | Automatic for repeated queries |

### Compact Mode

```python
# Enable compact mode for lower token usage
rag = RAGSystemWithLLM(
    client=weaviate_client,
    use_compact_mode=True,      # Reduce context size
    max_products=3,             # Fewer products
    max_reviews_per_product=2   # Fewer reviews
)
```

---

## Testing

### Test Scripts

| Script | Purpose |
|--------|---------|
| `scripts/test_query_router_demo.py` | Interactive classification testing |
| `scripts/test_multi_intent.py` | Multi-intent detection testing |
| `scripts/test_context_aware_router.py` | Follow-up resolution testing |
| `scripts/thesis_e2e_benchmark.py` | Full benchmark suite |

### Running Tests

```bash
# Activate virtual environment
.\venv\Scripts\activate

# Test query classification
python scripts/test_query_router_demo.py

# Test multi-intent detection
python scripts/test_multi_intent.py

# Test context-aware features
python scripts/test_context_aware_router.py

# Run full benchmark
python scripts/thesis_e2e_benchmark.py
```

### Unit Tests

```bash
# Run all unit tests
pytest tests/unit/ -v

# Run LLM-specific tests
pytest tests/unit/test_llm_client.py -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

### Test Output Example

```
Query Classification Test Results
=================================
Total Queries: 180
Correct: 176
Accuracy: 97.8%

Per-Type Performance:
  greeting:        100.0% (20/20)
  product_search:   96.0% (48/50)
  recommendation:   98.0% (49/50)
  comparison:      100.0% (15/15)
  ...
```

---

## Usage Examples

### Basic Usage

```python
from src.rag import RAGSystemWithLLM
from src.weaviate_setup import get_client

# Initialize
client = get_client()
rag = RAGSystemWithLLM(client)

# Process query
result = rag.process_query("Show me comfortable running shoes")

print(f"Type: {result['type']}")
print(f"Response: {result['response']}")
print(f"Products: {len(result['products'])}")
print(f"Tokens: {result['tokens_used']}")
```

### With Conversation History

```python
# First query
result1 = rag.process_query("Show me Nike shoes")

# Follow-up with context
history = [
    {"role": "user", "content": "Show me Nike shoes"},
    {"role": "assistant", "content": result1['response']}
]

result2 = rag.process_query(
    "Any in red?",
    conversation_history=history
)

# result2 resolves "Any in red?" to "Nike shoes in red"
```

### Direct LLM Client Usage

```python
from src.llm import LLMClient

llm = LLMClient()

# Classify query
classification = llm.classify_query(
    "Hi! Looking for running shoes",
    conversation_history=[]
)

print(f"Type: {classification['query_type']}")
print(f"Secondary: {classification['secondary_intent']}")
print(f"Confidence: {classification['confidence']}")

# Generate custom response
response = llm.generate_response(
    prompt="Summarize these product reviews: ...",
    system_prompt="You are a helpful shopping assistant.",
    temperature=0.5
)

print(response['content'])
```

### Chatbot Integration

```python
# scripts/chatbot.py provides full chatbot implementation
python scripts/chatbot.py
```

```
Amazon Fashion Assistant
========================
Type 'quit' to exit

You: Hi! Looking for comfortable running shoes
Assistant: Hello! I found several comfortable running shoes for you...

You: Any under $100?
Assistant: Here are options under $100...

You: quit
Goodbye!
```

---

## Troubleshooting

### Common Issues

#### Issue: OpenAI API Key Not Found

**Symptoms:** `AuthenticationError` or "API key not configured"

**Solutions:**
1. Verify `.env` file exists in project root
2. Check key format: `OPENAI_API_KEY=sk-...`
3. Ensure key is valid at https://platform.openai.com/api-keys
4. Restart application after adding key

#### Issue: Rate Limiting

**Symptoms:** `RateLimitError` or 429 status code

**Solutions:**
1. Implement exponential backoff (built into LLMClient)
2. Reduce request frequency
3. Add delay between requests in high-volume scenarios
4. Upgrade OpenAI plan for higher rate limits

#### Issue: Poor Response Quality

**Solutions:**
1. Adjust temperature:
   - Lower (0.3-0.5) for factual queries
   - Higher (0.7-0.9) for creative suggestions
2. Use higher-tier model: `model='gpt-4o'`
3. Improve prompt templates in `src/llm/prompt_templates.py`
4. Provide more context (increase max_reviews_per_product)

#### Issue: LLM Responses in Wrong Language

**Solution:**
System prompts specify English output. If issues persist:
1. Add language instruction to user prompts
2. Update `SYSTEM_PROMPTS` in `prompt_templates.py`

#### Issue: Slow Response Times

**Solutions:**
1. Enable compact mode for reduced token processing
2. Use gpt-4o-mini for faster responses
3. Implement response caching for repeated queries
4. Reduce max_products and max_reviews_per_product

---

## Performance Metrics

### Response Times

| Component | Time |
|-----------|------|
| Pattern Matching | <5ms |
| Weaviate Query | 50-200ms |
| Context Building | 10-50ms |
| LLM API Call | 1-3 seconds |
| **Total** | **1-3.5 seconds** |

### Optimization Tips

| Optimization | Impact | Implementation |
|--------------|--------|----------------|
| Parallel Processing | -200ms | Query Weaviate while building prompts |
| FAQ Caching | -1s (cached) | Cache common question responses |
| Response Streaming | Better UX | Implement streaming for real-time output |
| Pattern Matching | -1-2s | Quick patterns bypass LLM |

---

## Security Best Practices

| Practice | Priority | Implementation |
|----------|----------|----------------|
| Never commit `.env` | Critical | Add to `.gitignore` |
| Use environment variables | Critical | Store API keys securely |
| Rotate API keys | High | Monthly rotation recommended |
| Monitor usage | High | Set billing alerts on OpenAI |
| Rate limiting | Medium | Implement for public-facing apps |
| Input validation | Medium | Sanitize user inputs |
| Read-only credentials | Low | Use read-only Weaviate where possible |

---

## Future Enhancements

### Planned Features

| Feature | Status | Description |
|---------|--------|-------------|
| Response Streaming | Planned | Real-time token-by-token output |
| Multi-turn Conversations | Done | Maintain conversation context |
| Function Calling | Planned | Let LLM decide when to search |
| Custom Embeddings | Planned | Use OpenAI embeddings |
| Fine-tuning | Future | Custom model for fashion domain |
| Multi-language Support | Future | Detect and respond in user language |

### Implementation Roadmap

| Phase | Feature | Status |
|-------|---------|--------|
| 1 | Basic LLM integration | Done |
| 2 | Token tracking and cost monitoring | Done |
| 3 | Graceful fallback mechanisms | Done |
| 4 | LLM-based query classification (13 types) | Done |
| 5 | Multi-intent detection | Done |
| 6 | Context-aware follow-up resolution | Done |
| 7 | Conversation history support | Done |
| 8 | Response streaming | In Progress |
| 9 | Advanced caching layer | Planned |
| 10 | A/B testing framework | Planned |

---

## API Reference

### RAGSystemWithLLM

```python
class RAGSystemWithLLM:
    def __init__(
        self,
        client,
        llm_client=None,
        use_llm=True,
        max_products=5,
        max_reviews_per_product=3,
        use_compact_mode=False
    ):
        """
        Initialize RAG system with LLM support.
        
        Args:
            client: Weaviate client instance
            llm_client: LLMClient instance (auto-created if None)
            use_llm: Enable/disable LLM responses
            max_products: Maximum products to include
            max_reviews_per_product: Reviews per product
            use_compact_mode: Reduce token usage
        """
    
    def process_query(
        self, 
        user_query: str,
        conversation_history: list = None
    ) -> dict:
        """
        Process user query and return response.
        
        Args:
            user_query: User's input query
            conversation_history: Previous conversation turns
        
        Returns:
            {
                'type': str,
                'response': str,
                'tokens_used': int,
                'model': str,
                'products': list,
                'total_results': int,
                'query_info': {
                    'query_type': str,
                    'secondary_intent': str,
                    'refers_to_previous': bool,
                    'resolved_query': str
                }
            }
        """
```

### LLMClient

```python
class LLMClient:
    def __init__(
        self,
        api_key: str = None,
        model: str = "gpt-4o-mini",
        temperature: float = 0.7,
        max_tokens: int = 500,
        timeout: int = 30,
        retry_attempts: int = 3
    ):
        """Initialize OpenAI client."""
    
    def classify_query(
        self,
        query: str,
        conversation_history: list = None,
        use_cache: bool = True
    ) -> dict:
        """
        Classify user query using LLM.
        
        Returns:
            {
                'query_type': str,
                'secondary_intent': str,
                'confidence': float,
                'refers_to_previous': bool,
                'resolved_query': str,
                'continuation_context': dict,
                'reasoning': str
            }
        """
    
    def generate_response(
        self,
        prompt: str,
        system_prompt: str = None,
        temperature: float = None,
        max_tokens: int = None
    ) -> dict:
        """
        Generate LLM response.
        
        Returns:
            {
                'content': str,
                'model': str,
                'usage': {
                    'prompt_tokens': int,
                    'completion_tokens': int,
                    'total_tokens': int
                },
                'finish_reason': str
            }
        """
```

### LLMQueryRouter

```python
# src/rag/query_router_llm.py

class LLMQueryRouter:
    def __init__(self, llm_client: LLMClient, use_llm: bool = True):
        """Initialize router with LLM client."""
    
    def classify(
        self,
        query: str,
        conversation_history: list = None
    ) -> dict:
        """
        Classify query using hybrid approach.
        
        Pipeline:
        1. Quick pattern match (greeting/thanks/farewell)
        2. Semantic patterns (recency/review_quality/comparison)
        3. Multi-intent detection
        4. LLM classification with context
        5. Fallback heuristics
        
        Returns:
            Classification result with query_type, secondary_intent, etc.
        """

# Module-level convenience function
def classify_query(query: str, conversation_history: list = None) -> dict:
    """Classify query using global router instance."""
```

---

## Support

For issues or questions:

1. Check the troubleshooting section above
2. Review test scripts for usage examples
3. Examine source code in `src/llm/` and `src/rag/`
4. Check OpenAI documentation

---

## References

| Resource | URL |
|----------|-----|
| OpenAI API Documentation | https://platform.openai.com/docs |
| OpenAI Pricing | https://openai.com/pricing |
| Weaviate Documentation | https://weaviate.io/developers/weaviate |
| Project Architecture | [ARCHITECTURE.md](ARCHITECTURE.md) |
| Search Methods | [SEARCH_METHODS.md](SEARCH_METHODS.md) |
| Query Flow | [QUERY_FLOW.md](QUERY_FLOW.md) |

---

**Document Version:** 2.0  
**Last Updated:** 2024  
**Maintainer:** Project Team
