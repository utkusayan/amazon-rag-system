# Exception Handling Documentation

## Table of Contents

1. [Overview](#overview)
2. [Exception Hierarchy](#exception-hierarchy)
3. [Exception Classes](#exception-classes)
4. [Helper Functions](#helper-functions)
5. [Best Practices](#best-practices)
6. [Test Coverage](#test-coverage)
7. [Integration Example](#integration-example)
8. [References](#references)

---

## Overview

The `src/exceptions.py` module provides a comprehensive exception hierarchy for the Amazon RAG System, enabling precise error handling, user-friendly error messages, and detailed debugging information.

### System Features

| Feature | Description |
|---------|-------------|
| LLM-Based Classification | GPT-4o-mini for query routing (97.8% accuracy) |
| Multi-Intent Support | Handle greeting + product queries simultaneously |
| Context-Aware | Conversation history for follow-up detection |
| 13 Query Types | Comprehensive query classification |

### Test Coverage Summary

| Test Suite | Tests | Pass Rate |
|------------|-------|-----------|
| Exceptions | 55 | 100% |
| Context-Aware Routing | 27 | 100% |
| Multi-Intent Detection | 16 | 100% |
| **Total** | **98** | **100%** |

---

## Exception Hierarchy

```
Exception (Python built-in)
|
+-- RAGSystemError (Base class)
    |
    +-- WeaviateConnectionError
    +-- SearchError
    +-- LLMError
    |   +-- LLMConnectionError
    |   +-- LLMResponseError
    |   +-- LLMRateLimitError
    |   +-- LLMClassificationError
    |
    +-- QueryProcessingError
    |   +-- MultiIntentError
    |
    +-- ValidationError
    +-- ConfigurationError
    +-- DataLoadingError
    +-- NoResultsError
```

### Exception Categories

| Category | Exceptions | Purpose |
|----------|------------|---------|
| Base | RAGSystemError | Parent for all RAG exceptions |
| Database | WeaviateConnectionError | Database connectivity issues |
| Search | SearchError | Search operation failures |
| LLM | LLMError, LLMConnectionError, LLMResponseError, LLMRateLimitError, LLMClassificationError | LLM-related errors |
| Processing | QueryProcessingError, MultiIntentError | Query handling failures |
| Validation | ValidationError | Input validation failures |
| Configuration | ConfigurationError | Config issues |
| Data | DataLoadingError, NoResultsError | Data-related issues |

---

## Exception Classes

### Base Exception

#### RAGSystemError

Base exception for all RAG system errors.

```python
class RAGSystemError(Exception):
    def __init__(self, message: str, details: dict = None):
        self.message = message
        self.details = details or {}
    
    def to_dict(self) -> dict:
        """Convert exception to dictionary for logging/response."""
        return {
            'error_type': self.__class__.__name__,
            'message': self.message,
            'details': self.details
        }
```

**Usage:**

```python
from src.exceptions import RAGSystemError

try:
    raise RAGSystemError("Operation failed", {"step": 3, "reason": "timeout"})
except RAGSystemError as e:
    print(e.to_dict())
    # {'error_type': 'RAGSystemError', 'message': 'Operation failed', 
    #  'details': {'step': 3, 'reason': 'timeout'}}
```

---

### Database Exceptions

#### WeaviateConnectionError

Raised when Weaviate database connection fails.

| Attribute | Type | Description |
|-----------|------|-------------|
| message | str | Error message |
| details | dict | Additional context |

```python
from src.exceptions import WeaviateConnectionError

try:
    client = connect_to_weaviate()
except WeaviateConnectionError as e:
    print(f"Database error: {e}")
    # Default message: "Failed to connect to Weaviate"
```

---

### Search Exceptions

#### SearchError

Raised when search operations fail.

| Attribute | Type | Description |
|-----------|------|-------------|
| message | str | Error message |
| search_type | str | Type of search that failed (bm25, vector, rrf) |
| details | dict | Additional context |

```python
from src.exceptions import SearchError

raise SearchError(
    message="Vector search failed",
    search_type="vector",
    details={"query": "running shoes", "error": "timeout"}
)

error.search_type  # "vector"
```

---

### LLM Exceptions

#### LLMError

Base exception for all LLM-related errors.

#### LLMConnectionError

Raised when LLM API connection fails.

```python
from src.exceptions import LLMConnectionError

raise LLMConnectionError("Cannot reach OpenAI API")
# Default: "Failed to connect to LLM API"
```

#### LLMResponseError

Raised when LLM returns invalid response.

```python
from src.exceptions import LLMResponseError

raise LLMResponseError(
    "Unexpected response format",
    details={"response": response_data}
)
```

#### LLMRateLimitError

Raised when LLM rate limit is exceeded.

| Attribute | Type | Description |
|-----------|------|-------------|
| message | str | Error message |
| retry_after | int | Seconds to wait before retry |

```python
from src.exceptions import LLMRateLimitError

raise LLMRateLimitError(message="Too many requests", retry_after=60)

# Handle with retry logic
try:
    response = call_llm()
except LLMRateLimitError as e:
    print(f"Rate limited. Retry in {e.retry_after} seconds")
    time.sleep(e.retry_after)
```

#### LLMClassificationError

Raised when LLM-based query classification fails.

| Attribute | Type | Description |
|-----------|------|-------------|
| message | str | Error message |
| query | str | The query that failed to classify |
| fallback_used | bool | Whether fallback classification was used |

```python
from src.exceptions import LLMClassificationError

raise LLMClassificationError(
    message="Failed to classify query with context",
    details={
        "query": "What about Adidas?",
        "history_length": 3,
        "model": "gpt-4o-mini",
        "fallback_used": True
    }
)

# Error handling with fallback
try:
    result = llm_client.classify_query(query, conversation_history=history)
except LLMClassificationError as e:
    logger.warning(f"Classification failed, using fallback: {e}")
    result = fallback_classify(query)
```

---

### Processing Exceptions

#### QueryProcessingError

Raised when query processing fails.

| Attribute | Type | Description |
|-----------|------|-------------|
| message | str | Error message |
| query_type | str | Type of query that failed |

**Supported Query Types (13 total):**

| Type | Description |
|------|-------------|
| `greeting` | Hello, hi, hey, howdy |
| `farewell` | Bye, goodbye, see you |
| `thanks` | Thank you, thanks |
| `faq` | FAQ questions |
| `product_search` | Product search |
| `product_details` | Specific product info |
| `experience` | Customer experiences and aspects |
| `comparison` | Compare products |
| `recommendation` | Product suggestions |
| `availability` | Stock and sizing |
| `price` | Cost inquiries |
| `recency` | Latest products |
| `review_quality` | Review statistics |

```python
from src.exceptions import QueryProcessingError

# Standard usage
raise QueryProcessingError(
    "Failed to process comparison query",
    query_type="comparison"
)

# Multi-intent query failure
raise QueryProcessingError(
    "Failed to parse multi-intent query",
    query_type="multi_intent",
    details={
        "primary_intent": "product_search",
        "secondary_intent": "greeting",
        "query": "Hi! Find running shoes"
    }
)
```

#### ValidationError

Raised when input validation fails.

| Attribute | Type | Description |
|-----------|------|-------------|
| message | str | Error message |
| field | str | Name of the invalid field |

```python
from src.exceptions import ValidationError

raise ValidationError("Price cannot be negative", field="min_price")
error.field  # "min_price"
```

#### ConfigurationError

Raised when configuration is invalid.

| Attribute | Type | Description |
|-----------|------|-------------|
| message | str | Error message |
| config_key | str | Name of the invalid config key |

```python
from src.exceptions import ConfigurationError

raise ConfigurationError("API key not configured", config_key="OPENAI_API_KEY")
```

---

### Data Exceptions

#### DataLoadingError

Raised when data loading fails.

| Attribute | Type | Description |
|-----------|------|-------------|
| message | str | Error message |
| source | str | Data source that failed |

```python
from src.exceptions import DataLoadingError

raise DataLoadingError("Failed to load product data", source="products.jsonl")
```

#### NoResultsError

Raised when no results are found (not necessarily an error).

| Attribute | Type | Description |
|-----------|------|-------------|
| message | str | Error message |
| query | str | Query that returned no results |

```python
from src.exceptions import NoResultsError

raise NoResultsError("No matching products found", query="purple elephant shoes")
```

---

## Helper Functions

### create_error_response()

Creates a standardized error response dictionary.

```python
from src.exceptions import create_error_response, SearchError

try:
    results = search_products(query)
except SearchError as e:
    response = create_error_response(
        error=e,
        query_info={'query': query},
        include_traceback=False  # Set True for debugging
    )
```

**Response Structure:**

```python
{
    'type': 'error',
    'response': 'I encountered an issue while searching...',
    'products': [],
    'context': '',
    'query_info': {'query': query},
    'tokens_used': 0,
    'error_details': {
        'error_type': 'SearchError',
        'message': 'Search operation failed',
        'details': {...}
    }
}
```

### User-Friendly Messages

Each exception type generates appropriate user-friendly messages:

| Exception | User Message |
|-----------|--------------|
| `WeaviateConnectionError` | "I'm having trouble connecting to the database. Please try again in a moment." |
| `LLMConnectionError` | "I'm having trouble generating a response. Let me show you the results directly." |
| `LLMRateLimitError` | "I'm a bit busy right now. Please wait a moment and try again." |
| `SearchError` | "I encountered an issue while searching. Please try rephrasing your question." |
| `ValidationError` | "I couldn't understand your request. [specific error]" |
| `NoResultsError` | "I couldn't find any matching results. Try different search terms." |
| `QueryProcessingError` | "I had trouble processing your question. Could you rephrase it?" |
| Generic | "Something went wrong. Please try again or rephrase your question." |

---

## Best Practices

### 1. Catch Specific Exceptions First

```python
try:
    result = process_query(user_input)
except LLMRateLimitError as e:
    # Handle rate limiting specifically
    time.sleep(e.retry_after)
    result = process_query(user_input)  # Retry
except LLMError as e:
    # Handle other LLM errors
    result = fallback_response()
except RAGSystemError as e:
    # Catch-all for RAG errors
    response = create_error_response(e)
except Exception as e:
    # Unexpected errors
    logger.exception("Unexpected error")
    response = create_error_response(e)
```

### 2. Handle Multi-Intent Query Errors

```python
try:
    classification = query_router.classify(query, conversation_history)
    
    primary_type = classification['query_type']
    secondary_intent = classification.get('secondary_intent')
    
    if secondary_intent:
        greeting_prefix = get_greeting_prefix(secondary_intent)
        response = greeting_prefix + process_primary_intent(query, primary_type)
    else:
        response = process_query(query, primary_type)
        
except QueryProcessingError as e:
    if e.query_type == 'multi_intent':
        response = process_query(query, 'product_search')
    else:
        response = create_error_response(e)
```

### 3. Include Relevant Details

```python
raise SearchError(
    message="BM25 search failed",
    search_type="bm25",
    details={
        "query": user_query,
        "filters": {"min_price": 20, "category": "shoes"},
        "error_code": response.status_code
    }
)
```

### 4. Log Before Raising

```python
logger.error(f"Search failed for query '{query}': {error_message}")
raise SearchError(error_message, search_type="rrf")
```

### 5. Use to_dict() for Structured Logging

```python
except RAGSystemError as e:
    logger.error("RAG error", extra=e.to_dict())
```

---

## Test Coverage

### Exception Tests

**File:** `scripts/test_exceptions.py`

| Test Category | Tests | Passed |
|---------------|-------|--------|
| Base Exception | 6 | 6 |
| Inheritance | 12 | 12 |
| Specific Fields | 8 | 8 |
| Default Messages | 9 | 9 |
| create_error_response | 7 | 7 |
| User-Friendly Messages | 7 | 7 |
| Raising and Catching | 4 | 4 |
| Traceback | 2 | 2 |
| **Total** | **55** | **55** |

### Context-Aware Tests

**File:** `scripts/test_query_router_enhanced.py`

| Test Category | Tests | Passed |
|---------------|-------|--------|
| Basic Classification | 10 | 10 |
| Follow-up Detection | 8 | 8 |
| Pronoun Resolution | 5 | 5 |
| Filter Continuation | 4 | 4 |
| **Total** | **27** | **27** |

### Multi-Intent Tests

**File:** `scripts/test_multi_intent.py`

| Test Category | Tests | Passed |
|---------------|-------|--------|
| Pure Intents | 6 | 6 |
| Greeting + Query | 4 | 4 |
| Thanks + Query | 3 | 3 |
| Greeting Prefix | 3 | 3 |
| **Total** | **16** | **16** |

### Combined Results

| Test Suite | Tests | Pass Rate |
|------------|-------|-----------|
| Exceptions | 55 | 100% |
| Context-Aware Routing | 27 | 100% |
| Multi-Intent Detection | 16 | 100% |
| **Grand Total** | **98** | **100%** |

---

## Integration Example

```python
from src.rag import RAGSystemWithLLM
from src.rag.query_router_llm import classify_query
from src.exceptions import (
    RAGSystemError,
    SearchError,
    LLMRateLimitError,
    QueryProcessingError,
    create_error_response
)

def process_user_query(
    rag_system: RAGSystemWithLLM, 
    query: str,
    conversation_history: list = None
):
    """
    Process user query with comprehensive error handling.
    Supports multi-intent and context-aware classification.
    """
    try:
        # Validate query
        sanitized, is_valid, error = validate_query(query)
        if not is_valid:
            raise ValidationError(error, field="query")
        
        # LLM-based classification with context awareness
        classification = classify_query(sanitized, conversation_history)
        query_type = classification['query_type']
        secondary_intent = classification.get('secondary_intent')
        
        # Process with history for context-aware responses
        response = rag_system.process_query(
            sanitized, 
            conversation_history=conversation_history
        )
        
        # Handle multi-intent (e.g., "Hi! Find running shoes")
        if secondary_intent:
            greeting_prefix = rag_system._get_greeting_prefix(secondary_intent)
            if 'response' in response:
                response['response'] = greeting_prefix + response['response']
        
        return response
        
    except LLMRateLimitError as e:
        logger.warning(f"Rate limited, waiting {e.retry_after}s")
        time.sleep(e.retry_after)
        return rag_system.process_query(sanitized, conversation_history)
        
    except QueryProcessingError as e:
        if e.details.get('fallback_used'):
            logger.warning(f"Using fallback classification: {e.query_type}")
        return create_error_response(e, query_info={'query': query})
        
    except RAGSystemError as e:
        logger.error(f"RAG error: {e.to_dict()}")
        return create_error_response(e, query_info={'query': query})
        
    except Exception as e:
        logger.exception("Unexpected error")
        return create_error_response(e)
```

### Multi-Intent Query Flow Example

```
Query: "Hey! Can you find comfortable running shoes under $80?"

1. LLM Classification (gpt-4o-mini):
   {
     "query_type": "product_search",
     "secondary_intent": "greeting",
     "confidence": 0.95
   }

2. Greeting Prefix Applied:
   greeting_prefix = "Hello! "

3. Final Response:
   "Hello! Based on customer reviews, here are comfortable running shoes..."
```

---

## References

| Resource | Link |
|----------|------|
| Utils Module | [UTILS_MODULE.md](UTILS_MODULE.md) |
| LLM Integration | [LLM_INTEGRATION_GUIDE.md](LLM_INTEGRATION_GUIDE.md) |
| Query Flow | [QUERY_FLOW.md](QUERY_FLOW.md) |
| Architecture | [ARCHITECTURE.md](ARCHITECTURE.md) |

---

**Document Version:** 2.0  
**Last Updated:** December 2025  
**Test Pass Rate:** 100% (98 tests)
