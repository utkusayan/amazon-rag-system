# LLM Integration Guide

## Overview

This guide covers the integration of Large Language Models (LLMs) into the Amazon Product Search RAG system, enabling natural, conversational responses instead of structured data output.

## Architecture

### Components

```
┌─────────────────────────────────────────────────────────────┐
│                     User Query                               │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│              RAGSystemWithLLM (Orchestrator)                 │
│  • Query routing (greeting/FAQ/product/creative)             │
│  • Context retrieval from Weaviate                           │
│  • Prompt template selection                                 │
└───────────────────────┬─────────────────────────────────────┘
                        │
          ┌─────────────┼─────────────┐
          ▼             ▼             ▼
    ┌─────────┐   ┌──────────┐   ┌──────────┐
    │ Product │   │  Review  │   │   FAQ    │
    │ Search  │   │Retriever │   │ Matcher  │
    └────┬────┘   └────┬─────┘   └────┬─────┘
         │             │              │
         └─────────────┼──────────────┘
                       ▼
         ┌──────────────────────────┐
         │   Context Generation     │
         │  • Product formatting    │
         │  • Review aggregation    │
         │  • FAQ context building  │
         └──────────┬───────────────┘
                    │
                    ▼
         ┌──────────────────────────┐
         │  Prompt Templates        │
         │  • System prompts        │
         │  • User prompts          │
         │  • Temperature tuning    │
         └──────────┬───────────────┘
                    │
                    ▼
         ┌──────────────────────────┐
         │    LLM Client            │
         │  • OpenAI API calls      │
         │  • Retry logic           │
         │  • Token tracking        │
         │  • Error handling        │
         └──────────┬───────────────┘
                    │
                    ▼
         ┌──────────────────────────┐
         │  Natural Language        │
         │  Response                │
         │  + Token Usage Stats     │
         └──────────────────────────┘
```

## Configuration

### 1. Environment Setup

Create a `.env` file in the project root:

```bash
# OpenAI API Configuration
OPENAI_API_KEY=your_openai_api_key_here

# Optional: Override default models
# OPENAI_MODEL=gpt-3.5-turbo
# OPENAI_CREATIVE_MODEL=gpt-4o-mini
```

**Security Note**: Never commit `.env` to version control. The file is already in `.gitignore`.

### 2. LLM Configuration (config/config.py)

```python
LLM_CONFIG = {
    'provider': 'openai',
    'api_key': os.getenv('OPENAI_API_KEY'),
    'model': os.getenv('OPENAI_MODEL', 'gpt-3.5-turbo'),
    'creative_model': os.getenv('OPENAI_CREATIVE_MODEL', 'gpt-4o-mini'),
    'temperature': 0.7,
    'max_tokens': 500,
    'top_p': 1.0,
    'timeout': 30,
    'retry_attempts': 3
}
```

### 3. Temperature Settings by Query Type

| Query Type | Temperature | Use Case |
|------------|-------------|----------|
| FAQ | 0.3 | Factual, consistent answers |
| Product Search | 0.5 | Balanced recommendations |
| Creative/Styling | 0.8 | Creative outfit suggestions |

## Features

### 1. Natural Language Responses

**Before LLM Integration:**
```
Found 5 products matching your query.

Product 1: Women's Summer Dress
Price: $45.99
Rating: 4.5/5.0
...
```

**After LLM Integration:**
```
I found some great options for a comfortable blue summer dress under $50! 
Here are my top recommendations:

1. The "ZESICA Women's Summer Casual Dress" at $42.99 is perfect for your 
needs. It has a 4.6/5 rating and customers love its breathable fabric and 
comfortable fit. One reviewer mentioned: "Perfect for hot summer days, very 
comfortable and true to size."

2. For a slightly more elegant option, the "Amazon Essentials Women's 
Classic-Fit Short-Sleeve Crewneck Dress" at $28.50 offers excellent value...
```

### 2. Creative Styling Queries

Users can ask for outfit suggestions:
- "Create a stylish summer outfit for a beach party"
- "What should I wear for a casual office meeting?"
- "Suggest accessories to match a blue dress"

The system detects creative keywords (`create`, `outfit`, `look`, `style`) and adjusts temperature to 0.8 for more creative responses.

### 3. Token Tracking

Every LLM response includes:
```python
{
    'response': 'Natural language response...',
    'tokens_used': 347,
    'model': 'gpt-3.5-turbo',
    'type': 'product_search',
    'products': [...],
    ...
}
```

### 4. Graceful Fallback

If LLM fails (API error, rate limit, no API key):
- System automatically falls back to keyword-based responses
- User sees structured output instead of natural language
- No service interruption

## Cost Optimization

### Token Usage Strategies

1. **Compact Mode** (`use_compact_mode=True`):
   - Truncates product titles to 60 characters
   - Reduces review text length
   - Can save 30-40% on tokens

2. **Product Limiting**:
   ```python
   rag = RAGSystemWithLLM(
       client=client,
       max_products=3,  # Reduce from default 5
       max_reviews_per_product=2  # Reduce from default 3
   )
   ```

3. **Disable LLM for Simple Queries**:
   ```python
   rag = RAGSystemWithLLM(
       client=client,
       use_llm=False  # Falls back to structured responses
   )
   ```

### Estimated Costs (GPT-3.5-turbo)

| Query Type | Avg Tokens | Cost per Query |
|------------|-----------|----------------|
| Greeting | 50 | $0.00008 |
| FAQ | 150 | $0.00023 |
| Product Search | 400 | $0.00060 |
| Creative Styling | 600 | $0.00090 |

**Monthly estimate** (1000 queries):
- Light usage (mostly greetings/FAQ): ~$0.20
- Medium usage (mixed queries): ~$0.50
- Heavy usage (mostly product searches): ~$0.80

## Testing

### 1. Component Tests

Test individual components:

```bash
# Test LLM client
python scripts/test_llm_client.py

# Test prompt templates
python scripts/test_prompt_templates.py

# Test LLM RAG integration
python scripts/test_llm_rag_system.py
```

### 2. Chatbot Tests

Test end-to-end chatbot with LLM:

```bash
# Interactive test with options
python scripts/test_chatbot_llm.py
```

Select from:
1. Full chatbot LLM test (5 query types)
2. Comparison test (with vs without LLM)
3. Run both tests

### 3. Integration Test

Final comprehensive test:

```bash
python scripts/test_llm_integration_complete.py
```

This validates:
- ✅ All query types (greeting, FAQ, product, creative, thank you)
- ✅ Token tracking accuracy
- ✅ Error handling and retry logic
- ✅ Graceful fallback mechanisms
- ✅ Response quality metrics

## Usage Examples

### Basic Usage

```python
from src.rag.rag_system import RAGSystemWithLLM
import weaviate

# Connect to Weaviate
client = weaviate.connect_to_local(host='localhost', port=8079)

# Initialize RAG with LLM
rag = RAGSystemWithLLM(client=client, use_llm=True)

# Process query
response = rag.process_query("I need running shoes under $60")

print(response['response'])  # Natural language response
print(f"Tokens: {response['tokens_used']}")
print(f"Model: {response['model']}")
```

### Advanced Configuration

```python
# Custom LLM settings
from src.llm.llm_client import LLMClient

custom_llm = LLMClient(
    api_key="your_key",
    model="gpt-4o-mini",
    temperature=0.6,
    max_tokens=300,
    retry_attempts=5
)

rag = RAGSystemWithLLM(
    client=client,
    llm_client=custom_llm,
    max_products=3,
    use_compact_mode=True
)
```

### Interactive Chatbot

```bash
# Run chatbot with LLM enabled (default)
python scripts/chatbot.py
```

Features:
- Natural conversational interface
- Token usage display
- Conversation history
- Help and commands

## Troubleshooting

### Issue: "OPENAI_API_KEY not found"

**Solution**:
1. Create `.env` file in project root
2. Add: `OPENAI_API_KEY=your_key_here`
3. Verify python-dotenv is installed: `pip install python-dotenv`

### Issue: High token usage / costs

**Solutions**:
1. Enable compact mode: `use_compact_mode=True`
2. Reduce max products: `max_products=3`
3. Use GPT-3.5-turbo instead of GPT-4
4. Implement request caching for repeated queries

### Issue: Rate limit errors

**Solutions**:
1. LLM client has automatic retry with exponential backoff
2. Increase `retry_attempts` in LLM_CONFIG
3. Add delay between requests in high-volume scenarios
4. Upgrade OpenAI plan for higher rate limits

### Issue: Poor response quality

**Solutions**:
1. Adjust temperature:
   - Lower (0.3-0.5) for factual queries
   - Higher (0.7-0.9) for creative suggestions
2. Switch to GPT-4 for better quality: `model='gpt-4o-mini'`
3. Improve prompt templates in `src/llm/prompt_templates.py`
4. Provide more context (increase max_reviews_per_product)

### Issue: LLM responses in wrong language

**Solution**:
System prompts specify English output. If issues persist:
1. Add language instruction to user prompts
2. Update `SYSTEM_PROMPTS` in `prompt_templates.py`

## Performance Metrics

### Response Times (approximate)

| Component | Time |
|-----------|------|
| Weaviate Query | 50-200ms |
| Context Building | 10-50ms |
| LLM API Call | 1-3 seconds |
| **Total** | **1-3.5 seconds** |

### Optimization Tips

1. **Parallel Processing**: Query Weaviate while building prompts
2. **Caching**: Cache FAQ responses for common questions
3. **Streaming**: Implement streaming for real-time output (advanced)

## Security Best Practices

1. ✅ Never commit `.env` file to git
2. ✅ Use environment variables for API keys
3. ✅ Rotate API keys regularly
4. ✅ Monitor usage and set billing alerts
5. ✅ Implement rate limiting for public-facing applications
6. ✅ Validate and sanitize user inputs
7. ✅ Use read-only Weaviate credentials where possible

## Future Enhancements

### Planned Features

1. **Response Streaming**: Real-time token-by-token output
2. **Multi-turn Conversations**: Maintain conversation context
3. **Function Calling**: Let LLM decide when to search products
4. **Embeddings**: Use OpenAI embeddings instead of Weaviate's
5. **Fine-tuning**: Custom model for fashion/product domain
6. **Multi-language Support**: Detect user language and respond accordingly

### Implementation Roadmap

1. ✅ Basic LLM integration (GPT-3.5/GPT-4)
2. ✅ Token tracking and cost monitoring
3. ✅ Graceful fallback mechanisms
4. 🔄 Response streaming (in progress)
5. ⏳ Conversation memory
6. ⏳ Advanced caching layer
7. ⏳ A/B testing framework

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
    
    def process_query(self, user_query: str) -> dict:
        """
        Process user query and return response.
        
        Returns:
            {
                'type': str,  # greeting, faq, product_search, etc.
                'response': str,  # Natural language response
                'tokens_used': int,  # LLM tokens consumed
                'model': str,  # Model used
                'products': list,  # Product results
                'total_results': int,
                'query_info': dict
            }
        """
```

### LLMClient

```python
class LLMClient:
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-3.5-turbo",
        temperature: float = 0.7,
        max_tokens: int = 500,
        timeout: int = 30,
        retry_attempts: int = 3
    ):
        """Initialize OpenAI client."""
    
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

## Support

For issues or questions:
1. Check troubleshooting section above
2. Review test scripts for usage examples
3. Examine source code in `src/llm/` and `src/rag/`
4. Check OpenAI documentation: https://platform.openai.com/docs

## License

Same as main project license.
