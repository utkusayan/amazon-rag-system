"""
Product search module for RAG system.
Provides BM25 keyword search with filtering capabilities.
"""
import weaviate
from weaviate.classes.query import Filter
from typing import List, Dict, Optional, Any


def search_products(
    client: weaviate.WeaviateClient,
    query: str,
    collection_name: str = "AmazonProducts",
    limit: int = 10
) -> List[Dict[str, Any]]:
    """
    Search products using BM25 keyword search.
    
    Args:
        client: Weaviate client instance
        query: Search query string
        collection_name: Name of the products collection
        limit: Maximum number of results to return
    
    Returns:
        List of product dictionaries with properties
    """
    products = client.collections.get(collection_name)
    
    # BM25 search on title, description, features
    result = products.query.bm25(
        query=query,
        limit=limit
    )
    
    # Convert to list of dictionaries
    product_list = []
    for obj in result.objects:
        product = {
            'parent_asin': obj.properties.get('parent_asin'),
            'title': obj.properties.get('title'),
            'price': obj.properties.get('price'),
            'average_rating': obj.properties.get('average_rating'),
            'rating_number': obj.properties.get('rating_number'),
            'main_category': obj.properties.get('main_category'),
            'store': obj.properties.get('store'),
            'features': obj.properties.get('features', ''),
            'description': obj.properties.get('description', ''),
        }
        product_list.append(product)
    
    return product_list


def apply_filters(
    client: weaviate.WeaviateClient,
    query: str,
    collection_name: str = "AmazonProducts",
    min_price: Optional[float] = None,
    max_price: Optional[float] = None,
    min_rating: Optional[float] = None,
    category: Optional[str] = None,
    limit: int = 10
) -> List[Dict[str, Any]]:
    """
    Search products with additional filters.
    
    Args:
        client: Weaviate client instance
        query: Search query string
        collection_name: Name of the products collection
        min_price: Minimum price filter
        max_price: Maximum price filter
        min_rating: Minimum rating filter
        category: Category filter
        limit: Maximum number of results
    
    Returns:
        List of filtered product dictionaries
    """
    products = client.collections.get(collection_name)
    
    # Build filter conditions
    filters = []
    
    if min_price is not None:
        filters.append(Filter.by_property("price").greater_or_equal(min_price))
    
    if max_price is not None:
        filters.append(Filter.by_property("price").less_or_equal(max_price))
    
    if min_rating is not None:
        filters.append(Filter.by_property("average_rating").greater_or_equal(min_rating))
    
    if category is not None:
        filters.append(Filter.by_property("main_category").equal(category))
    
    # Combine filters with AND
    if filters:
        if len(filters) == 1:
            combined_filter = filters[0]
        else:
            combined_filter = filters[0]
            for f in filters[1:]:
                combined_filter = combined_filter & f
        
        # BM25 search with filters
        result = products.query.bm25(
            query=query,
            filters=combined_filter,
            limit=limit
        )
    else:
        # No filters, just BM25 search
        result = products.query.bm25(
            query=query,
            limit=limit
        )
    
    # Convert to list of dictionaries
    product_list = []
    for obj in result.objects:
        product = {
            'parent_asin': obj.properties.get('parent_asin'),
            'title': obj.properties.get('title'),
            'price': obj.properties.get('price'),
            'average_rating': obj.properties.get('average_rating'),
            'rating_number': obj.properties.get('rating_number'),
            'main_category': obj.properties.get('main_category'),
            'store': obj.properties.get('store'),
            'features': obj.properties.get('features', ''),
            'description': obj.properties.get('description', ''),
        }
        product_list.append(product)
    
    return product_list


def search_by_category(
    client: weaviate.WeaviateClient,
    category: str,
    collection_name: str = "AmazonProducts",
    min_rating: float = 4.0,
    limit: int = 10
) -> List[Dict[str, Any]]:
    """
    Get top-rated products in a specific category.
    
    Args:
        client: Weaviate client instance
        category: Category name to filter by
        collection_name: Name of the products collection
        min_rating: Minimum rating threshold
        limit: Maximum number of results
    
    Returns:
        List of product dictionaries
    """
    products = client.collections.get(collection_name)
    
    # Filter by category and rating
    result = products.query.fetch_objects(
        filters=Filter.by_property("main_category").equal(category)
        & Filter.by_property("average_rating").greater_or_equal(min_rating),
        limit=limit
    )
    
    # Convert to list of dictionaries
    product_list = []
    for obj in result.objects:
        product = {
            'parent_asin': obj.properties.get('parent_asin'),
            'title': obj.properties.get('title'),
            'price': obj.properties.get('price'),
            'average_rating': obj.properties.get('average_rating'),
            'rating_number': obj.properties.get('rating_number'),
            'main_category': obj.properties.get('main_category'),
            'store': obj.properties.get('store'),
            'features': obj.properties.get('features', ''),
            'description': obj.properties.get('description', ''),
        }
        product_list.append(product)
    
    return product_list


def get_product_by_asin(
    client: weaviate.WeaviateClient,
    parent_asin: str,
    collection_name: str = "AmazonProducts"
) -> Optional[Dict[str, Any]]:
    """
    Get a specific product by its parent ASIN.
    
    Args:
        client: Weaviate client instance
        parent_asin: Product parent ASIN
        collection_name: Name of the products collection
    
    Returns:
        Product dictionary or None if not found
    """
    products = client.collections.get(collection_name)
    
    result = products.query.fetch_objects(
        filters=Filter.by_property("parent_asin").equal(parent_asin),
        limit=1
    )
    
    if not result.objects:
        return None
    
    obj = result.objects[0]
    product = {
        'parent_asin': obj.properties.get('parent_asin'),
        'title': obj.properties.get('title'),
        'price': obj.properties.get('price'),
        'average_rating': obj.properties.get('average_rating'),
        'rating_number': obj.properties.get('rating_number'),
        'main_category': obj.properties.get('main_category'),
        'store': obj.properties.get('store'),
        'features': obj.properties.get('features', ''),
        'description': obj.properties.get('description', ''),
        'details': obj.properties.get('details', ''),
    }
    
    return product
