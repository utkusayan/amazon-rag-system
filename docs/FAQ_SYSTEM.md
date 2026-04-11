# FAQ System Documentation

**Last Updated:** December 2025

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [FAQ Categories](#faq-categories)
4. [Keyword Matching Logic](#keyword-matching-logic)
5. [Response Format](#response-format)
6. [Adding New FAQ Categories](#adding-new-faq-categories)
7. [Integration with LLM](#integration-with-llm)
8. [Testing](#testing)
9. [Statistics](#statistics)
10. [Best Practices](#best-practices)
11. [Troubleshooting](#troubleshooting)

---

## Overview

The Amazon RAG Chatbot includes a comprehensive FAQ (Frequently Asked Questions) system that provides instant, accurate responses to common customer inquiries. The system supports 28 FAQ categories covering all aspects of e-commerce customer support.

### System Features

| Feature | Description |
|---------|-------------|
| LLM-Based Classification | `gpt-4o-mini` detects FAQ queries with context awareness |
| Multi-Intent Support | Handles "Hi! What's your return policy?" (greeting + FAQ) |
| Context-Aware | Follow-up questions like "What about exchanges?" understood |
| Hybrid Routing | Fast patterns + LLM fallback for best performance |

---

## Architecture

### Components

| File | Purpose |
|------|---------|
| `src/rag/constants.py` | FAQ_KEYWORDS and FAQ_RESPONSES definitions |
| `src/rag/rag_system.py` | `_get_faq_response_with_llm()` method |
| `src/rag/query_router_llm.py` | LLM-based FAQ detection (hybrid router) |
| `src/rag/handlers/faq_handler.py` | Standalone FAQHandler class |
| `src/llm/llm_client.py` | LLM classification with JSON output |
| `src/llm/prompt_templates.py` | FAQ classification prompts |

### Flow Diagram

```
User Query: "Hi! What's your return policy?"
       |
       v
+-------------------------------------------+
| Step 1: Quick Pattern Match               |
| - Not pure greeting (has additional content)|
| - Result: None --> Use LLM                |
+-------------------------------------------+
       |
       v
+-------------------------------------------+
| Step 2: LLM Classification (gpt-4o-mini)  |
| Output: {                                 |
|   "query_type": "faq",                    |
|   "secondary_intent": "greeting",         |
|   "confidence": 0.95                      |
| }                                         |
+-------------------------------------------+
       |
       v
+-------------------------------------------+
| Step 3: FAQ Handler                       |
| - Keyword match: "return policy" --> return|
| - Get response from FAQ_RESPONSES         |
+-------------------------------------------+
       |
       v
+-------------------------------------------+
| Step 4: Multi-Intent Response Assembly    |
| greeting_prefix = "Hello! "               |
| final = greeting_prefix + faq_response    |
+-------------------------------------------+
       |
       v
Final Response: "Hello! [Return Policy]..."
```

---

## FAQ Categories

### Returns and Refunds (4 categories)

| Category | Keywords | Description |
|----------|----------|-------------|
| `return` | return, send back, return policy | Return policy information |
| `refund` | refund status, money back | Refund processing details |
| `exchange` | exchange, swap, change size | Exchange policy |

### Shipping and Delivery (4 categories)

| Category | Keywords | Description |
|----------|----------|-------------|
| `shipping` | ship, shipping cost, shipping time | Shipping options and costs |
| `delivery` | delivery, when will it arrive | Delivery timeframes |
| `track` | track, tracking | Order tracking instructions |
| `international_shipping` | ship internationally, overseas | International shipping info |

### Payment and Billing (4 categories)

| Category | Keywords | Description |
|----------|----------|-------------|
| `payment` | payment, credit card, paypal | Payment methods accepted |
| `payment_problem` | payment failed, card declined | Payment troubleshooting |
| `promo_code` | promo code, discount code, coupon | Promo code usage |
| `gift_card` | gift card, redeem gift | Gift card redemption |

### Account Management (3 categories)

| Category | Keywords | Description |
|----------|----------|-------------|
| `account` | account, login, sign in | Account management |
| `password` | password, forgot password | Password help |
| `delete_account` | delete account, close account | Account closure |

### Order Management (3 categories)

| Category | Keywords | Description |
|----------|----------|-------------|
| `cancel_order` | cancel order, cancellation | Order cancellation |
| `order_status` | order status, where is my order | Order status checking |
| `missing_order` | missing order, never arrived | Missing order help |

### Product Information (4 categories)

| Category | Keywords | Description |
|----------|----------|-------------|
| `warranty` | warranty, guarantee | Warranty information |
| `size_guide` | size guide, how to measure | Sizing assistance |
| `care` | care, clean, wash | Product care instructions |
| `authenticity` | authentic, genuine, fake | Authenticity guarantee |

### Security and Privacy (2 categories)

| Category | Keywords | Description |
|----------|----------|-------------|
| `security` | security, secure, privacy | Security information |
| `fraud` | fraud, scam, suspicious | Fraud reporting |

### Special Services (3 categories)

| Category | Keywords | Description |
|----------|----------|-------------|
| `gift` | gift wrap, send as gift | Gift options |
| `subscription` | subscription, subscribe | Subscription services |
| `feedback` | feedback, leave a review | Feedback submission |

### Support (1 category)

| Category | Keywords | Description |
|----------|----------|-------------|
| `contact` | contact, support, customer service | Contact information |

---

## Keyword Matching Logic

The FAQ system uses **priority-based keyword matching**:

1. **Specific keywords first**: "delete account" matches before "account"
2. **Phrase matching**: Multi-word phrases like "payment failed" are checked first
3. **Fallback to general**: Unmatched queries get a general help response

### Matching Order (Critical)

```python
faq_keyword_mappings = [
    # More specific patterns first
    (['delete account', 'close account'], 'delete_account'),  # Before 'account'
    (['payment failed', 'was declined'], 'payment_problem'),   # Before 'payment'
    (['payment secure', 'safe to pay'], 'security'),           # Before 'payment'
    
    # General patterns last
    (['payment', 'pay', 'credit card'], 'payment'),
    (['account', 'login', 'sign in'], 'account'),
]
```

---

## Response Format

All FAQ responses follow a consistent format:

```
**Category Title**

**Section Header:**
- Bullet point 1
- Bullet point 2
- Bullet point 3

**Action Steps:**
1. Step one
2. Step two
3. Step three

**Tip:** Additional helpful information
```

### Response Features

| Feature | Purpose |
|---------|---------|
| Markdown formatting | For clarity and readability |
| Bullet points | For easy scanning |
| Numbered steps | For processes and procedures |
| Timeframes | Set expectations (e.g., "5-7 business days") |
| Contact information | When relevant |

---

## Adding New FAQ Categories

### Step 1: Add Keywords (constants.py)

```python
FAQ_KEYWORDS = {
    # ... existing categories ...
    'new_category': [
        'keyword1', 'keyword2', 'multi word keyword'
    ],
}
```

### Step 2: Add Response (constants.py)

```python
FAQ_RESPONSES = {
    # ... existing responses ...
    'new_category': (
        "**Category Title**\n\n"
        "- Point 1\n"
        "- Point 2\n"
        "- Point 3\n\n"
        "**How to:**\n"
        "1. Step one\n"
        "2. Step two"
    ),
}
```

### Step 3: Add Keyword Mapping (rag_system.py and faq_handler.py)

```python
faq_keyword_mappings = [
    # ... existing mappings ...
    (['keyword1', 'keyword2'], 'new_category'),
]
```

### Step 4: Add Tests (test_faq_system.py)

```python
test_cases = [
    # ... existing tests ...
    ("User query with keyword1?", "new_category"),
]
```

---

## Integration with LLM

The FAQ system uses **LLM-based classification** with `gpt-4o-mini` for intelligent query routing.

### LLM Classification (Primary Method)

```python
# src/rag/query_router_llm.py
class LLMQueryRouter:
    def classify(self, query: str, conversation_history: list = None) -> dict:
        """
        Classify query using LLM with multi-intent support.
        
        Returns:
            {
                'query_type': 'faq',
                'secondary_intent': 'greeting' | 'thanks' | None,
                'confidence': 0.95,
                'reasoning': 'Query asks about return policy'
            }
        """
        # Step 1: Quick pattern match (fast path)
        quick_result = quick_pattern_match(query)
        if quick_result:
            return quick_result
        
        # Step 2: LLM classification with JSON output
        result = self.llm_client.classify_query(query, conversation_history)
        return result
```

### Multi-Intent FAQ Handling

The system detects when users combine greetings with FAQ questions:

```python
# Example: "Hey! What's your return policy?"
classification = {
    'query_type': 'faq',
    'secondary_intent': 'greeting',  # Multi-intent detected
    'confidence': 0.95
}

# RAG system prepends greeting prefix
if secondary_intent == 'greeting':
    greeting_prefix = random.choice(["Hello! ", "Hi there! ", "Hey! "])
    response = greeting_prefix + faq_response
```

### Context-Aware FAQ Follow-ups

The system understands follow-up FAQ questions:

```python
# Conversation:
# User: "What's your return policy?"
# Bot: "You can return items within 30 days..."
# User: "What about exchanges?"  <-- Follow-up detected

classification = {
    'query_type': 'faq',           # Still FAQ type
    'refers_to_previous': True,     # Context needed
    'continuation_context': {'topic': 'returns'},
    'resolved_query': 'What is the exchange policy?'  # Expanded query
}
```

### LLM Enhancement Features

| Feature | Description |
|---------|-------------|
| Natural Language | Understands varied phrasings of same question |
| Multi-Intent | Handles "Hi! + FAQ question" combinations |
| Context-Aware | Resolves "What about X?" follow-ups |
| Hybrid Approach | Fast patterns + LLM for best performance |
| Conversational | More natural response generation |

---

## Testing

### Run FAQ Tests

```bash
python scripts/test_faq_system.py
python scripts/test_multi_intent.py         # Multi-intent tests
python scripts/test_query_router_demo.py    # Context-aware tests
```

### Test Coverage

| Test Suite | Tests | Description |
|------------|-------|-------------|
| FAQ Keywords Structure | 37 | Validates FAQ_KEYWORDS |
| FAQ Responses Structure | 28 | Validates FAQ_RESPONSES |
| Keyword Matching Logic | 30 | Tests query routing |
| FAQ Handler Class | 8 | Tests handler functionality |
| Response Quality | 35 | Validates response content |
| **FAQ Subtotal** | **138** | **100% pass rate** |

| Test Suite (LLM) | Tests | Description |
|------------------|-------|-------------|
| Multi-Intent FAQ | 4 | "Hi! What's return policy?" |
| Context-Aware FAQ | 3 | Follow-up FAQ questions |
| LLM Classification | 5 | FAQ type detection |
| **LLM Tests** | **12** | **100% pass rate** |

### Multi-Intent FAQ Test Examples

```python
# test_multi_intent.py - FAQ-specific tests
test_cases = [
    # Pure FAQ
    ("What is your return policy?", "faq", None),
    
    # Greeting + FAQ (multi-intent)
    ("Hi! What's your shipping policy?", "faq", "greeting"),
    ("Hello, how do I track my order?", "faq", "greeting"),
    
    # Thanks + FAQ follow-up
    ("Thanks! What about exchanges?", "faq", "thanks"),
]
```

---

## Statistics

| Metric | Value |
|--------|-------|
| FAQ Categories | 28 |
| Total Keywords | 162+ |
| Avg. Response Length | ~300 characters |
| Test Coverage | 150 tests (100%) |
| LLM Model | gpt-4o-mini |
| Multi-Intent Support | Yes |
| Context-Aware | Yes |

---

## Best Practices

1. **Keep responses concise** - Users want quick answers
2. **Include actionable steps** - Tell users what to do
3. **Provide timeframes** - Set expectations
4. **Offer alternatives** - Multiple contact methods
5. **Use consistent formatting** - Markdown for readability
6. **Test new categories** - Add tests for all changes

---

## Troubleshooting

### Query Not Matching Expected Category

1. Check keyword order in `faq_keyword_mappings`
2. Verify keyword exists in mapping list
3. Check for substring conflicts (e.g., "pay" in "payment")
4. Check LLM classification output with debug logging

### Response Not Appearing

1. Verify key exists in `FAQ_RESPONSES`
2. Check spelling of category key
3. Ensure constants.py is imported correctly

### LLM Classification Issues

| Issue | Solution |
|-------|----------|
| Multi-intent not detected | Ensure query has clear greeting + FAQ pattern |
| Wrong query_type | Check `query_router_llm.py` quick patterns |
| Context not used | Verify `conversation_history` is passed |
| Fallback triggered | Check LLM API connection and rate limits |

### Debug LLM Classification

```python
# Enable debug logging
import logging
logging.getLogger('src.rag.query_router_llm').setLevel(logging.DEBUG)

# Check classification result
from src.rag.query_router_llm import LLMQueryRouter
router = LLMQueryRouter()
result = router.classify("Hi! What's return policy?", conversation_history=[])
print(result)
# Expected: {'query_type': 'faq', 'secondary_intent': 'greeting', ...}
```

### Multi-Intent Greeting Prefix Missing

1. Check `secondary_intent` field in classification result
2. Verify `_get_greeting_prefix()` method in `rag_system.py`
3. Ensure response assembly includes prefix

```python
# Check greeting prefix logic
from src.rag.rag_system import RAGSystemWithLLM
rag = RAGSystemWithLLM(client)
prefix = rag._get_greeting_prefix('greeting')
print(prefix)  # Should be "Hello! " or similar
```

---

## File Structure

```
src/
+-- rag/
|   +-- constants.py           # FAQ_KEYWORDS, FAQ_RESPONSES
|   +-- rag_system.py          # FAQ handling in RAG pipeline
|   +-- query_router_llm.py    # Hybrid FAQ detection
|   +-- handlers/
|       +-- faq_handler.py     # Standalone FAQHandler class
|
+-- llm/
    +-- llm_client.py          # LLM API calls
    +-- prompt_templates.py    # FAQ classification prompts

tests/
+-- unit/
|   +-- test_faq_system.py     # FAQ unit tests
+-- integration/
    +-- test_multi_intent.py   # Multi-intent tests
```

---

## References

- [LLM Integration Guide](LLM_INTEGRATION_GUIDE.md)
- [Query Flow Documentation](QUERY_FLOW.md)
- [Architecture Overview](ARCHITECTURE.md)

---

*Last Updated: December 2025*
