"""
Weaviate setup package.
"""
from .connection import connect_to_weaviate, validate_loaded_data
from .schema import create_products_collection, create_reviews_collection, setup_weaviate_collections
from .loader import (
    load_products_to_weaviate,
    load_reviews_to_weaviate,
    clear_checkpoints,
    get_loading_status,
    LoadingProgress
)

__all__ = [
    'connect_to_weaviate',
    'validate_loaded_data',
    'create_products_collection',
    'create_reviews_collection',
    'setup_weaviate_collections',
    'load_products_to_weaviate',
    'load_reviews_to_weaviate',
    'clear_checkpoints',
    'get_loading_status',
    'LoadingProgress'
]
