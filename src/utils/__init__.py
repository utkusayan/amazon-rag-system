"""
Utility modules for the Amazon RAG system.
"""
from .logging_config import (
    setup_logging,
    get_logger,
    set_log_level,
    configure_rag_logging,
    RAGLogger,
    DEFAULT_FORMAT,
    SIMPLE_FORMAT,
    DETAILED_FORMAT,
)
from .validation import (
    validate_query,
    sanitize_query,
    is_potentially_malicious,
    validate_price,
    validate_rating,
    validate_limit,
    validate_asin,
    validate_search_params,
    clean_text_for_display,
    extract_safe_number,
    MAX_QUERY_LENGTH,
    MIN_QUERY_LENGTH,
)
from .cache import (
    SimpleCache,
    CacheEntry,
    cached,
    generate_search_cache_key,
    generate_llm_cache_key,
    get_search_cache,
    get_llm_cache,
    clear_all_caches,
    get_cache_stats,
)
from .timing import LatencyTracker, track_latency

__all__ = [
    # Logging
    'setup_logging',
    'get_logger',
    'set_log_level',
    'configure_rag_logging',
    'RAGLogger',
    'DEFAULT_FORMAT',
    'SIMPLE_FORMAT',
    'DETAILED_FORMAT',
    # Validation
    'validate_query',
    'sanitize_query',
    'is_potentially_malicious',
    'validate_price',
    'validate_rating',
    'validate_limit',
    'validate_asin',
    'validate_search_params',
    'clean_text_for_display',
    'extract_safe_number',
    'MAX_QUERY_LENGTH',
    'MIN_QUERY_LENGTH',
    # Caching
    'SimpleCache',
    'CacheEntry',
    'cached',
    'generate_search_cache_key',
    'generate_llm_cache_key',
    'get_search_cache',
    'get_llm_cache',
    'clear_all_caches',
    'get_cache_stats',
    # Timing
    'LatencyTracker',
    'track_latency',
]

