"""
RAG (Retrieval-Augmented Generation) system for Amazon Reviews chatbot.
"""
from .product_search import (
    search_products,
    apply_filters,
    search_by_category,
    get_product_by_asin
)
from .review_retriever import (
    get_top_reviews,
    get_reviews_by_rating,
    get_review_summary,
    filter_reviews,
    get_diverse_reviews
)
from .context_generator import (
    build_product_context,
    build_review_context,
    combine_context,
    estimate_token_count,
    truncate_context_to_tokens,
    build_compact_context
)
from .query_router import (
    detect_query_type,
    extract_price_range,
    extract_rating_threshold,
    extract_search_keywords,
    parse_query,
    route_query,
    is_greeting,
    is_thank_you,
    get_query_intent
)
from .rag_system import RAGSystem, RAGSystemWithLLM

__all__ = [
    'search_products',
    'apply_filters',
    'search_by_category',
    'get_product_by_asin',
    'get_top_reviews',
    'get_reviews_by_rating',
    'get_review_summary',
    'filter_reviews',
    'get_diverse_reviews',
    'build_product_context',
    'build_review_context',
    'combine_context',
    'estimate_token_count',
    'truncate_context_to_tokens',
    'build_compact_context',
    'detect_query_type',
    'extract_price_range',
    'extract_rating_threshold',
    'extract_search_keywords',
    'parse_query',
    'route_query',
    'is_greeting',
    'is_thank_you',
    'get_query_intent',
    'RAGSystem',
    'RAGSystemWithLLM',
]
