"""
RAG (Retrieval-Augmented Generation) system for Amazon Reviews chatbot.

This module provides a complete RAG pipeline for product search and
customer review retrieval.

Main Components:
- RAGSystemWithLLM: Main orchestrator with LLM integration
- RAGSystem: Basic RAG system without LLM
- Product search: BM25, vector, and RRF hybrid search
- Review retrieval: BM25 keyword search (reviews have no vectorization)
- Query routing: Classify and route user queries
- Context generation: Build LLM-ready context

Handlers (src.rag.handlers):
- FAQHandler: Handle FAQ queries
- ExperienceHandler: Handle experience/aspect queries
- ComparisonHandler: Handle product comparison queries
"""

# =============================================================================
# Main RAG Systems
# =============================================================================
from .rag_system import RAGSystem, RAGSystemWithLLM

# =============================================================================
# Product Search Functions
# =============================================================================
from .product_search import (
    # Primary search methods
    bm25_search_products,
    vector_search_products,
    rrf_search_products,
    # Filtered search
    bm25_search_with_filters,
    vector_search_with_filters,
    # Utility functions
    get_product_by_asin,
    get_products_by_asins,
    # Aliases for backward compatibility
    search_products,
    apply_filters,
)

# =============================================================================
# Review Retrieval Functions
# =============================================================================
from .review_retriever import (
    # Primary retrieval
    get_top_reviews,
    get_reviews_by_rating,
    get_review_summary,
    get_diverse_reviews,
    # BM25 search (reviews have no vectorization!)
    bm25_search_reviews,
    enhanced_bm25_search_reviews,
    # Experience/aspect search
    search_reviews_for_experience,
    search_reviews_by_aspect_bm25,
    # Composite scoring (Phase 2 upgrade)
    select_high_value_reviews,
)

# =============================================================================
# Context Generation
# =============================================================================
from .context_generator import (
    build_product_context,
    build_review_context,
    combine_context,
    build_compact_context,
    estimate_token_count,
)

# =============================================================================
# Query Routing
# =============================================================================
from .query_router import (
    detect_query_type,
    route_query,
    parse_query,
    is_greeting,
    is_thank_you,
    detect_aspect,
    # Intent detection
    is_experience_query,
    is_comparison_query,
    is_creative_query,
    get_query_intent,
)

# =============================================================================
# Constants (from centralized location)
# =============================================================================
from .constants import (
    ASPECT_KEYWORDS,
    FAQ_KEYWORDS,
    EXPERIENCE_PATTERNS,
    COMPARISON_KEYWORDS,
    CREATIVE_KEYWORDS,
    FAQ_RESPONSES,
    DEFAULT_MIN_RATING,
    DEFAULT_MAX_PRODUCTS,
)

# =============================================================================
# Handlers
# =============================================================================
from .handlers import (
    FAQHandler,
    ExperienceHandler,
    ComparisonHandler,
)

# =============================================================================
# New modules (Phase 2 upgrade)
# =============================================================================
from .reranker import rerank_products, rerank_reviews
from .evidence_compressor import EvidenceCompressor


__all__ = [
    # Main RAG systems
    'RAGSystem',
    'RAGSystemWithLLM',
    
    # Product search
    'bm25_search_products',
    'vector_search_products',
    'rrf_search_products',
    'bm25_search_with_filters',
    'vector_search_with_filters',
    'get_product_by_asin',
    'get_products_by_asins',
    'search_products',  # Alias for bm25_search_products
    'apply_filters',    # Alias for bm25_search_with_filters
    
    # Review retrieval
    'get_top_reviews',
    'get_reviews_by_rating',
    'get_review_summary',
    'get_diverse_reviews',
    'bm25_search_reviews',
    'enhanced_bm25_search_reviews',
    'search_reviews_for_experience',
    'search_reviews_by_aspect_bm25',
    
    # Context generation
    'build_product_context',
    'build_review_context',
    'combine_context',
    'build_compact_context',
    'estimate_token_count',
    
    # Query routing
    'detect_query_type',
    'route_query',
    'parse_query',
    'is_greeting',
    'is_thank_you',
    'detect_aspect',
    'is_experience_query',
    'is_comparison_query',
    'is_creative_query',
    'get_query_intent',
    
    # Constants
    'ASPECT_KEYWORDS',
    'FAQ_KEYWORDS',
    'EXPERIENCE_PATTERNS',
    'COMPARISON_KEYWORDS',
    'CREATIVE_KEYWORDS',
    'FAQ_RESPONSES',
    'DEFAULT_MIN_RATING',
    'DEFAULT_MAX_PRODUCTS',
    
    # Handlers
    'FAQHandler',
    'ExperienceHandler',
    'ComparisonHandler',
    
    # Phase 2 upgrade modules
    'rerank_products',
    'rerank_reviews',
    'EvidenceCompressor',
    'select_high_value_reviews',
]

