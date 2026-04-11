"""
Configuration settings for the Amazon Reviews RAG project.

Features:
- Environment-based configuration (development/production)
- Type-safe configuration with validation
- Centralized constants
"""
from pathlib import Path
from typing import Dict, Any, Optional, List
import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# =============================================================================
# ENVIRONMENT DETECTION
# =============================================================================
ENVIRONMENT = os.getenv('RAG_ENVIRONMENT', 'development')  # 'development', 'production', 'testing'
DEBUG = os.getenv('RAG_DEBUG', 'false').lower() == 'true'

# =============================================================================
# PROJECT PATHS
# =============================================================================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
SRC_DIR = PROJECT_ROOT / 'src'
LOGS_DIR = PROJECT_ROOT / 'logs'
CACHE_DIR = PROJECT_ROOT / '.cache'

# Create directories if they don't exist
LOGS_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)

# Data files
PRODUCTS_FILE = DATA_DIR / 'meta_Clothing_Shoes_and_Jewelry.jsonl'
REVIEWS_FILE = DATA_DIR / 'Clothing_Shoes_and_Jewelry.jsonl'
SAMPLED_PRODUCTS_FILE = DATA_DIR / 'sampled_products.jsonl'
SAMPLED_REVIEWS_FILE = DATA_DIR / 'sampled_reviews.jsonl'
SAMPLING_INFO_FILE = DATA_DIR / 'sampling_info.json'

# =============================================================================
# CONFIGURATION VALIDATION
# =============================================================================
def validate_config(config: Dict[str, Any], schema: Dict[str, type], name: str) -> None:
    """
    Validate configuration dictionary against a schema.
    
    Args:
        config: Configuration dictionary to validate
        schema: Expected types for each key
        name: Configuration name for error messages
    
    Raises:
        ValueError: If validation fails
    """
    for key, expected_type in schema.items():
        if key not in config:
            raise ValueError(f"{name}: Missing required key '{key}'")
        if not isinstance(config[key], expected_type):
            raise ValueError(
                f"{name}: Key '{key}' must be {expected_type.__name__}, "
                f"got {type(config[key]).__name__}"
            )

def validate_range(value: float, min_val: float, max_val: float, name: str) -> float:
    """Validate that a value is within a range."""
    if not min_val <= value <= max_val:
        raise ValueError(f"{name} must be between {min_val} and {max_val}, got {value}")
    return value

# =============================================================================
# FILTERING CRITERIA
# =============================================================================
FILTER_CONFIG: Dict[str, Any] = {
    'max_products': 50000,
    'min_rating_count': 20,
    'min_avg_rating': 3.0,
    'min_price': 5.0,
    'max_price': 500.0,
    'verified_only': True,
    'min_text_length': 50
}

# =============================================================================
# WEAVIATE CONFIGURATION
# =============================================================================
WEAVIATE_CONFIG: Dict[str, Any] = {
    'host': os.getenv('WEAVIATE_HOST', 'localhost'),
    'port': int(os.getenv('WEAVIATE_PORT', '8079')),
    'grpc_port': int(os.getenv('WEAVIATE_GRPC_PORT', '50051')),
    'timeout': 30,  # Connection timeout in seconds
    'retry_on_failure': True,
    'max_retries': 3
}

# =============================================================================
# COLLECTION NAMES
# =============================================================================
PRODUCTS_COLLECTION: str = 'AmazonProducts'
REVIEWS_COLLECTION: str = 'AmazonReviews'

# =============================================================================
# BATCH LOADING SETTINGS
# =============================================================================
BATCH_CONFIG: Dict[str, int] = {
    'batch_size': 100,
    'concurrent_requests': 4
}

# Loading settings with rate limit handling
LOADING_CONFIG: Dict[str, Any] = {
    # Product loading (50K items, fast)
    'products': {
        'batch_size': 100,
        'concurrent_requests': 4,
        'checkpoint_interval': 5000,
        'max_retries': 5,
    },
    # Review loading (9M items, needs rate limit handling)
    'reviews': {
        'batch_size': 50,  # Smaller batches to avoid rate limits
        'concurrent_requests': 2,  # Fewer concurrent requests
        'checkpoint_interval': 10000,  # Save progress every 10K
        'max_retries': 5,
        'rate_limit_delay': 0.0,  # Increase if hitting rate limits (e.g., 0.5)
    },
    'resume_from_checkpoint': True,  # Auto-resume interrupted loads
}

# =============================================================================
# RAG SETTINGS
# =============================================================================
RAG_CONFIG: Dict[str, Any] = {
    'max_products': 3,
    'max_reviews_per_product': 5,
    'max_context_tokens': 500,
    'min_rating_default': 3.5,
    'search_limit': 10,
    'use_compact_mode': False,
    'review_sort_by': 'helpful_vote',  # 'helpful_vote', 'rating', 'timestamp'
}

# =============================================================================
# SEARCH SETTINGS
# =============================================================================
SEARCH_CONFIG: Dict[str, Any] = {
    'search_method': 'rrf',  # 'bm25', 'vector', or 'rrf'
    'bm25_limit': 10,
    'min_rating_default': 3.5,
    'max_price_default': 1000.0,
    'verified_reviews_only': True,
    'min_review_text_length': 30,
    # RRF-specific settings
    'rrf_k': 60,  # RRF constant (typically 20-100)
    'rrf_fetch_limit': 100,  # Fetch more results for better fusion
    'rrf_final_limit': 10,  # Final number of results after fusion
    # Cross-encoder reranking (Phase 1 upgrade)
    'rerank_enabled': True,  # Enable cross-encoder reranking after RRF
    'rerank_model': 'cross-encoder/ms-marco-MiniLM-L-6-v2',  # Lightweight cross-encoder
    'rerank_candidates': 20,  # Number of RRF candidates to rerank
}

# =============================================================================
# EVIDENCE COMPRESSION SETTINGS (Phase 2 upgrade)
# =============================================================================
EVIDENCE_CONFIG: Dict[str, Any] = {
    'compression_enabled': True,
    'similarity_threshold': 0.55,  # Jaccard overlap to consider duplicate
    'max_context_tokens': 400,  # Token budget for compressed evidence
    'max_review_chars': 250,  # Max chars per review snippet
}

# =============================================================================
# STRUCTURED OUTPUT & NO-ANSWER POLICY (Phase 2 upgrade)
# =============================================================================
GENERATION_CONFIG: Dict[str, Any] = {
    'structured_output_enabled': True,  # Request JSON structured responses from LLM
    'no_answer_policy_enabled': True,  # Decline when evidence is insufficient
    'min_evidence_count': 2,  # Minimum reviews needed to answer confidently
    'low_confidence_threshold': 0.3,  # Below this, trigger no-answer
}

# =============================================================================
# QUERY DETECTION SETTINGS (LLM-BASED ROUTING)
# =============================================================================
QUERY_DETECTION_CONFIG: Dict[str, Any] = {
    'use_llm_classification': True,   # Enable LLM-based classification (recommended)
    'confidence_threshold': 0.7,      # Use LLM when rule confidence < this
    'min_query_length': 2,            # Minimum query length in characters
    'max_query_length': 500,          # Maximum query length in characters
    'enable_multi_intent': False,     # Enable multi-intent detection (future)
    'cache_classifications': True,    # Cache LLM classifications for repeated queries
}

# =============================================================================
# REVIEW SEARCH SETTINGS (NEW - for helpful_vote/timestamp queries)
# =============================================================================
REVIEW_SEARCH_CONFIG: Dict[str, Any] = {
    'min_helpful_votes': 20,  # Minimum helpful votes for quality search
    'recency_days_default': 30,  # Default days for "recent" queries
    'max_reviews_to_aggregate': 1000,  # Max reviews to scan for aggregation
}

# =============================================================================
# FAQ RESPONSES
# =============================================================================
FAQ_CONFIG: Dict[str, Any] = {
    'enable_faq': True,
    'faq_responses': {
        'return': "Our return policy allows returns within 30 days of purchase. Items must be unused and in original packaging. Contact customer service to initiate a return.",
        'shipping': "We offer free shipping on orders over $25. Standard shipping takes 5-7 business days. Express shipping (2-3 days) is available for an additional fee.",
        'track': "You can track your order using the tracking number sent to your email. Visit our website and enter the tracking number in the 'Track Order' section.",
        'payment': "We accept all major credit cards, debit cards, PayPal, and Amazon Pay. All transactions are secure and encrypted.",
        'warranty': "Most products come with a manufacturer's warranty. Warranty details are provided on the product page. Extended warranties may be available for purchase.",
        'contact': "You can contact us via email at support@amazon.com or call our customer service at 1-888-280-4331 (24/7 support available).",
    }
}

# =============================================================================
# CHATBOT SETTINGS
# =============================================================================
CHATBOT_CONFIG: Dict[str, Any] = {
    'welcome_message': " Welcome! I'm your AI shopping assistant for Amazon Clothing, Shoes & Jewelry. I can help you discover products, compare options, read customer reviews, and answer questions about shipping, returns, and more. What are you looking for today?",
    'goodbye_message': "Thanks for shopping with me! Feel free to come back anytime. Have a wonderful day!",
    'error_message': "Oops! Something went wrong on my end. Please try rephrasing your question or try again in a moment.",
    'max_conversation_history': 10,
    'page_size': 3,  # Products per page in pagination
}

# =============================================================================
# CACHING SETTINGS (NEW)
# =============================================================================
CACHE_CONFIG: Dict[str, Any] = {
    'enable_query_cache': True,
    'cache_ttl_seconds': 3600,  # 1 hour cache TTL
    'max_cache_size': 100,  # Maximum number of cached queries
    'cache_llm_responses': True,  # Cache LLM responses
}

# =============================================================================
# LLM CONFIGURATION
# =============================================================================
# Model Selection Guide (December 2025):
# - gpt-4o-mini: Best price/performance ($0.15/1M input, $0.60/1M output) - RECOMMENDED
# - gpt-4o: Higher quality ($2.50/1M input) - use for premium applications
# - gpt-4.1-mini: Latest generation, slightly better than 4o-mini
# - gpt-3.5-turbo: Legacy, more expensive than 4o-mini with lower quality
LLM_CONFIG: Dict[str, Any] = {
    'provider': 'openai',  # 'together', 'openai', or 'local'
    'api_key': os.getenv('OPENAI_API_KEY'),  # Load from environment variable
    'model': os.getenv('OPENAI_MODEL', 'gpt-4o-mini'),  # Single model for all queries (best cost/quality)
    'temperature': 0.7,  # Default temperature (0.0 - 1.0)
    'max_tokens': 500,  # Maximum tokens in response
    'top_p': 0.9,  # Nucleus sampling parameter
    'timeout': 30,  # Request timeout in seconds
    'retry_attempts': 3,  # Number of retry attempts on failure
    'enable_streaming': False,  # Enable response streaming (future feature)
}

# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================
LOGGING_CONFIG: Dict[str, Any] = {
    'level': 'DEBUG' if DEBUG else 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'log_to_file': ENVIRONMENT == 'production',
    'log_file': LOGS_DIR / 'rag_system.log',
    'max_log_size': 10 * 1024 * 1024,  # 10MB
    'backup_count': 5,
}

# =============================================================================
# VALIDATION (Run at import time)
# =============================================================================
def _validate_all_configs() -> None:
    """Validate all configurations at module load time."""
    # Validate LLM config
    if LLM_CONFIG.get('temperature') is not None:
        validate_range(LLM_CONFIG['temperature'], 0.0, 2.0, 'LLM temperature')
    
    if LLM_CONFIG.get('max_tokens') is not None:
        validate_range(LLM_CONFIG['max_tokens'], 1, 4096, 'LLM max_tokens')
    
    # Validate search config
    if SEARCH_CONFIG.get('rrf_k') is not None:
        validate_range(SEARCH_CONFIG['rrf_k'], 1, 1000, 'RRF k constant')
    
    # Validate RAG config
    if RAG_CONFIG.get('max_products') is not None:
        validate_range(RAG_CONFIG['max_products'], 1, 50, 'RAG max_products')

# Run validation
try:
    _validate_all_configs()
except ValueError as e:
    import warnings
    warnings.warn(f"Configuration validation warning: {e}")

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
def get_config_summary() -> Dict[str, Any]:
    """Get a summary of current configuration for logging/debugging."""
    return {
        'environment': ENVIRONMENT,
        'debug': DEBUG,
        'llm_model': LLM_CONFIG.get('model'),
        'search_method': SEARCH_CONFIG.get('search_method'),
        'weaviate_host': WEAVIATE_CONFIG.get('host'),
        'cache_enabled': CACHE_CONFIG.get('enable_query_cache'),
    }
