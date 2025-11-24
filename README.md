# Amazon Reviews RAG Project

Review-Augmented Product Recommendation System for Amazon Clothing, Shoes, and Jewelry using Retrieval Augmented Generation (RAG).

## Project Structure

```
project_of_school/
├── data/                                    # Data directory
│   ├── Clothing_Shoes_and_Jewelry.jsonl   # Raw reviews data
│   ├── meta_Clothing_Shoes_and_Jewelry.jsonl  # Raw products metadata
│   ├── sampled_products.jsonl             # Filtered products (generated)
│   ├── sampled_reviews.jsonl              # Filtered reviews (generated)
│   └── sampling_info.json                 # Sampling metadata (generated)
│
├── config/                                  # Configuration
│   └── config.py                           # Project configuration settings
│
├── src/                                     # Source code
│   ├── data_processing/                    # Data processing modules
│   │   ├── __init__.py
│   │   ├── filters.py                      # Data filtering functions
│   │   ├── loaders.py                      # Data loading utilities
│   │   └── statistics.py                   # Statistics calculation
│   │
│   ├── weaviate_setup/                     # Weaviate setup modules
│   │   ├── __init__.py
│   │   ├── connection.py                   # Weaviate connection utilities
│   │   ├── schema.py                       # Collection schema definitions
│   │   └── loader.py                       # Data loading to Weaviate
│   │
│   ├── rag/                                # RAG system modules
│   │   ├── __init__.py
│   │   ├── product_search.py               # Product search functionality
│   │   ├── review_retriever.py             # Review retrieval
│   │   ├── context_generator.py            # Context generation
│   │   ├── query_router.py                 # Query routing logic
│   │   └── rag_system.py                   # Main RAG orchestrator
│   │
│   └── llm/                                # LLM integration modules
│       ├── __init__.py
│       ├── llm_client.py                   # OpenAI client wrapper
│       └── prompt_templates.py             # Prompt engineering templates
│
├── scripts/                                 # Executable scripts
│   ├── 1_filter_data.py                   # Step 1: Filter and prepare data
│   ├── 2_setup_weaviate.py                # Step 2: Setup Weaviate and load data
│   ├── chatbot.py                         # Interactive chatbot (AI-powered)
│   ├── test_llm_client.py                 # Test LLM client
│   ├── test_prompt_templates.py           # Test prompt templates
│   ├── test_llm_rag_system.py             # Test LLM RAG integration
│   ├── test_chatbot_llm.py                # Test chatbot with LLM
│   └── test_llm_integration_complete.py   # Comprehensive test suite
│
├── .env                                     # Environment variables (API keys)
├── .env.example                            # Environment template
├── .gitignore                              # Git ignore rules
├── C1M5_Assignment (1).ipynb              # Original assignment notebook
├── LLM_INTEGRATION_GUIDE.md               # LLM integration documentation
└── README.md                               # This file
```

## Setup Instructions

### Prerequisites

1. **Python 3.8+** installed
2. **Weaviate** running locally on port 8079 (see C1M5_Assignment.ipynb for setup)
3. **Required Python packages:**

```bash
pip install numpy weaviate-client tqdm openai python-dotenv
```

### Data Preparation

The Amazon Reviews 2023 dataset should be placed in the `data/` directory:
- `Clothing_Shoes_and_Jewelry.jsonl` - Review data
- `meta_Clothing_Shoes_and_Jewelry.jsonl` - Product metadata

Download from: https://amazon-reviews-2023.github.io/

### Environment Setup (for LLM Features)

To enable AI-powered responses, create a `.env` file in the project root:

```bash
# .env
OPENAI_API_KEY=your_openai_api_key_here
```

**Note**: You can get an API key from [OpenAI Platform](https://platform.openai.com/api-keys).
The chatbot will work in fallback mode without an API key, but responses won't be AI-generated.

## Usage

### Step 1: Filter and Prepare Data

This script filters the raw Amazon Reviews data based on quality criteria and creates manageable subsets.

```bash
python scripts/1_filter_data.py
```

**What it does:**
- Filters products with ≥20 ratings, rating ≥3.0, price $5-$500
- Filters reviews that are verified purchases with ≥50 character text
- Validates ASIN consistency between products and reviews
- Calculates comprehensive statistics
- Saves filtered data to `data/sampled_products.jsonl` and `data/sampled_reviews.jsonl`

**Default configuration** (in `config/config.py`):
- Max products: 50,000
- Min rating count: 20
- Min average rating: 3.0
- Price range: $5 - $500
- Verified purchases only: True
- Min review text length: 50 characters

### Step 2: Setup Weaviate and Load Data

This script creates Weaviate collections and loads the filtered data for vector search.

```bash
python scripts/2_setup_weaviate.py
```

**What it does:**
- Connects to local Weaviate instance
- Creates `AmazonProducts` collection with product schema
- Creates `AmazonReviews` collection with review schema
- Loads filtered products and reviews using batch processing
- Validates loaded data with sample semantic searches

**Collections created:**
- **AmazonProducts**: Product metadata with semantic search on title, features, description
- **AmazonReviews**: Customer reviews with semantic search on review text

### Step 3: Run the AI-Powered Chatbot

Launch the interactive chatbot for natural, conversational product search:

```bash
python scripts/chatbot.py
```

**What it does:**
- Provides AI-powered product recommendations
- Answers FAQ questions naturally
- Creates outfit and styling suggestions
- Filters by price, rating, and other criteria
- Shows token usage and costs for transparency

**Example queries:**
- "I need a comfortable blue dress for summer under $50"
- "Create a stylish outfit for a beach party"
- "Find running shoes with excellent reviews"
- "What is your return policy?"

### Testing

Run comprehensive tests to validate the system:

```bash
# Test all LLM integration components
python scripts/test_llm_integration_complete.py

# Test chatbot with LLM
python scripts/test_chatbot_llm.py

# Test individual components
python scripts/test_llm_client.py
python scripts/test_prompt_templates.py
python scripts/test_llm_rag_system.py
```

## Configuration

Edit `config/config.py` to customize:

```python
# Filtering criteria
FILTER_CONFIG = {
    'max_products': 50000,          # Maximum products to sample
    'min_rating_count': 20,         # Minimum number of ratings
    'min_avg_rating': 3.0,          # Minimum average rating
    'min_price': 5.0,               # Minimum price
    'max_price': 500.0,             # Maximum price
    'verified_only': True,          # Only verified purchase reviews
    'min_text_length': 50           # Minimum review text length
}

# Weaviate configuration
WEAVIATE_CONFIG = {
    'host': 'localhost',
    'port': 8079,
    'grpc_port': 50050
}

# LLM Configuration (for AI-powered responses)
LLM_CONFIG = {
    'provider': 'openai',
    'api_key': os.getenv('OPENAI_API_KEY'),
    'model': 'gpt-3.5-turbo',          # Fast, cost-effective
    'creative_model': 'gpt-4o-mini',   # Better quality for creative queries
    'temperature': 0.7,
    'max_tokens': 500,
    'timeout': 30,
    'retry_attempts': 3
}

# RAG Configuration
RAG_CONFIG = {
    'max_products': 5,                  # Products to show
    'max_reviews_per_product': 3,       # Reviews per product
    'use_compact_mode': False           # Enable to reduce token usage
}
```

For detailed LLM configuration and optimization, see [LLM_INTEGRATION_GUIDE.md](LLM_INTEGRATION_GUIDE.md).

## Data Schema

### Product Schema (AmazonProducts)
- `parent_asin`: Product identifier
- `title`: Product name
- `average_rating`: Average rating (1-5)
- `rating_number`: Number of ratings
- `price`: Price in USD
- `main_category`: Product category
- `store`: Store name
- `features`: Product features (concatenated)
- `description`: Product description (concatenated)
- `details`: Additional details (JSON string)

### Review Schema (AmazonReviews)
- `parent_asin`: Links to product
- `asin`: Specific product variant
- `user_id`: Reviewer identifier
- `rating`: Review rating (1-5)
- `title`: Review title
- `text`: Review content (semantic search field)
- `verified_purchase`: Boolean flag
- `helpful_vote`: Number of helpful votes
- `timestamp`: Review timestamp

## Progress Tracking

### Completed Steps ✓
1. ✓ Data filtering pipeline
2. ✓ Data loading utilities
3. ✓ Statistics calculation
4. ✓ Weaviate schema definition
5. ✓ Weaviate data loading
6. ✓ Project structure conversion from notebook
7. ✓ RAG system implementation (6 modules)
8. ✓ Query routing (greeting, FAQ, product search)
9. ✓ Review-augmented product recommendations
10. ✓ LLM integration (OpenAI GPT-3.5/GPT-4)
11. ✓ AI-powered chatbot with natural responses
12. ✓ Token tracking and cost monitoring
13. ✓ Comprehensive test suites

## Features

### 🤖 AI-Powered Responses
- Natural, conversational product recommendations
- Context-aware answers to customer questions
- Creative outfit and styling suggestions
- Temperature-optimized responses (factual vs creative)

### 🔍 Advanced Product Search
- Semantic search using Weaviate vector database
- Filter by price, rating, category
- Review-augmented recommendations
- Multi-criteria query parsing

### 💡 Smart Query Routing
- Automatic detection of query type (greeting, FAQ, product search, creative)
- Specialized handling for each query type
- Graceful fallback when LLM unavailable

### 📊 Transparency & Monitoring
- Token usage tracking for every query
- Cost estimation display
- Model attribution (shows which GPT model was used)
- Performance metrics

### 🛡️ Robust Error Handling
- Retry logic with exponential backoff
- Graceful degradation (works without LLM)
- Comprehensive error messages
- Input validation

## Cost Optimization

The system includes several features to minimize API costs:

1. **Compact Mode**: Reduces token usage by 30-40%
   ```python
   RAG_CONFIG['use_compact_mode'] = True
   ```

2. **Smart Model Selection**: 
   - GPT-3.5-turbo for general queries (~$0.0006 per query)
   - GPT-4o-mini for creative queries when needed

3. **Token Tracking**: Monitor usage in real-time

4. **Temperature Tuning**: 
   - Low (0.3) for FAQs = shorter, factual responses
   - Medium (0.5) for product search = balanced
   - High (0.8) for creative = more detailed

**Estimated monthly cost** (1000 queries): $0.20 - $0.80

## Documentation

- **[LLM_INTEGRATION_GUIDE.md](LLM_INTEGRATION_GUIDE.md)**: Comprehensive guide for LLM integration
  - Architecture diagram
  - Configuration options
  - Cost optimization strategies
  - Troubleshooting guide
  - API reference

## Future Enhancements

Potential improvements for the system:
- Response streaming for real-time output
- Multi-turn conversation memory
- Advanced caching layer for common queries
- Multi-language support
- Fine-tuned models for fashion domain
- A/B testing framework for response quality

## Notes

- The lint errors for weaviate imports are expected until the package is installed
- Batch loading uses 100 items per batch with 4 concurrent requests for optimal performance
- Review text is truncated to 2000 characters to prevent embedding issues
- UUIDs are generated deterministically from parent_asin for products and from parent_asin+user_id+timestamp for reviews

## License

This project is for educational purposes as part of the RAG course assignment.
