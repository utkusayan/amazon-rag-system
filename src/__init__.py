"""
Amazon RAG System - Source Package

A Retrieval-Augmented Generation (RAG) system for Amazon product reviews.

Main Components:
================
- rag: Core RAG pipeline (search, retrieval, routing, context generation)
- llm: LLM integration (OpenAI client, prompt templates)
- data_processing: Data preparation and filtering
- weaviate_setup: Database setup and loading
- utils: Logging utilities
- exceptions: Custom exception classes

Quick Start:
============
    from src.rag import RAGSystemWithLLM
    from src.weaviate_setup import connect_to_weaviate
    
    client = connect_to_weaviate()
    rag = RAGSystemWithLLM(client)
    response = rag.process_query("Find comfortable running shoes")
"""

# Convenient top-level imports for most common use cases
from .rag import RAGSystem, RAGSystemWithLLM
from .weaviate_setup import connect_to_weaviate

# Import custom exceptions for easy access
from .exceptions import (
    RAGSystemError,
    WeaviateConnectionError,
    SearchError,
    LLMError,
    LLMConnectionError,
    LLMResponseError,
    LLMRateLimitError,
    QueryProcessingError,
    ValidationError,
    ConfigurationError,
    DataLoadingError,
    NoResultsError,
    create_error_response
)

__all__ = [
    # Core classes
    'RAGSystem',
    'RAGSystemWithLLM',
    'connect_to_weaviate',
    # Exceptions
    'RAGSystemError',
    'WeaviateConnectionError',
    'SearchError',
    'LLMError',
    'LLMConnectionError',
    'LLMResponseError',
    'LLMRateLimitError',
    'QueryProcessingError',
    'ValidationError',
    'ConfigurationError',
    'DataLoadingError',
    'NoResultsError',
    'create_error_response',
]

__version__ = '1.0.0'


