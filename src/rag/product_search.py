"""
Product search module for RAG system.
Provides BM25 keyword search with filtering capabilities.
"""
import logging
import weaviate
from weaviate.classes.query import Filter
from typing import List, Dict, Optional, Any

# Module logger
logger = logging.getLogger(__name__)


# ============================================================================
# Helper Functions
# ============================================================================

def _convert_product_object(obj, include_details: bool = False) -> Dict[str, Any]:
    """
    Convert Weaviate product object to dictionary.
    
    Args:
        obj: Weaviate object
        include_details: Whether to include the 'details' field
    
    Returns:
        Product dictionary
    """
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
    
    if include_details:
        product['details'] = obj.properties.get('details', '')
    
    return product


# ============================================================================
# BM25 Keyword Search Functions
# ============================================================================

def bm25_search_products(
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
    logger.debug(f"BM25 search: query='{query}', limit={limit}")
    
    try:
        products = client.collections.get(collection_name)
        
        # BM25 search on title, description, features
        result = products.query.bm25(
            query=query,
            limit=limit
        )
        
        # Convert to list of dictionaries using helper
        results = [_convert_product_object(obj) for obj in result.objects]
        logger.info(f"BM25 search completed: query='{query[:50]}{'...' if len(query) > 50 else ''}' -> {len(results)} results")
        return results
    except Exception as e:
        logger.error(f"BM25 search failed: query='{query}', error={e}")
        raise


def bm25_search_with_filters(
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
    Search products with BM25 and additional filters.
    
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
    
    # Convert to list of dictionaries using helper
    return [_convert_product_object(obj) for obj in result.objects]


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
    
    # Convert to list of dictionaries using helper
    return [_convert_product_object(obj) for obj in result.objects]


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
    
    # Use helper with details included
    return _convert_product_object(result.objects[0], include_details=True)


def get_products_by_asins(
    client: weaviate.WeaviateClient,
    parent_asins: List[str],
    collection_name: str = "AmazonProducts"
) -> List[Dict[str, Any]]:
    """
    Get multiple products by their parent ASINs.
    
    Used for reverse lookup: given ASINs from reviews, fetch product details.
    This is essential for the review-first search flow.
    
    Args:
        client: Weaviate client instance
        parent_asins: List of product parent ASINs
        collection_name: Name of the products collection
    
    Returns:
        List of product dictionaries (preserves order of input ASINs)
    """
    if not parent_asins:
        return []
    
    products_collection = client.collections.get(collection_name)
    products = []
    
    # Fetch each product (could be optimized with batch query)
    for asin in parent_asins:
        result = products_collection.query.fetch_objects(
            filters=Filter.by_property("parent_asin").equal(asin),
            limit=1
        )
        
        if result.objects:
            products.append(_convert_product_object(result.objects[0], include_details=True))
    
    logger.info(f"Fetched {len(products)} products from {len(parent_asins)} ASINs")
    return products


# ============================================================================
# Vector Semantic Search Functions
# ============================================================================

def vector_search_products(
    client: weaviate.WeaviateClient,
    query: str,
    collection_name: str = "AmazonProducts",
    limit: int = 10
) -> List[Dict[str, Any]]:
    """
    Search products using vector semantic search.
    
    Args:
        client: Weaviate client instance
        query: Search query string
        collection_name: Name of the products collection
        limit: Maximum number of results to return
    
    Returns:
        List of product dictionaries with properties
    """
    logger.debug(f"Vector search: query='{query}', limit={limit}")
    
    try:
        products = client.collections.get(collection_name)
        
        # Vector semantic search
        result = products.query.near_text(
            query=query,
            limit=limit
        )
        
        # Convert to list of dictionaries using helper
        results = [_convert_product_object(obj) for obj in result.objects]
        logger.info(f"Vector search completed: query='{query[:50]}{'...' if len(query) > 50 else ''}' -> {len(results)} results")
        return results
    except Exception as e:
        logger.error(f"Vector search failed: query='{query}', error={e}")
        raise


def vector_search_with_filters(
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
    Search products with vector semantic search and additional filters.
    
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
        
        # Vector search with filters
        result = products.query.near_text(
            query=query,
            filters=combined_filter,
            limit=limit
        )
    else:
        # No filters, just vector search
        result = products.query.near_text(
            query=query,
            limit=limit
        )
    
    # Convert to list of dictionaries using helper
    return [_convert_product_object(obj) for obj in result.objects]


# ============================================================================
# Reciprocal Rank Fusion (RRF) Hybrid Search
# ============================================================================

def reciprocal_rank_fusion(
    bm25_results: List[Dict[str, Any]],
    vector_results: List[Dict[str, Any]],
    k: int = 60
) -> List[Dict[str, Any]]:
    """
    Merge BM25 and vector search results using Reciprocal Rank Fusion.
    
    RRF formula: score(d) = sum over all rankings( 1 / (k + rank(d)) )
    
    Args:
        bm25_results: Results from BM25 search
        vector_results: Results from vector search
        k: Constant to avoid division by zero (default 60)
    
    Returns:
        Merged and ranked list of products
    """
    # Dictionary to store RRF scores and product data
    rrf_scores = {}
    product_data = {}
    
    # Process BM25 results
    for rank, product in enumerate(bm25_results, start=1):
        asin = product['parent_asin']
        rrf_scores[asin] = rrf_scores.get(asin, 0.0) + (1.0 / (k + rank))
        if asin not in product_data:
            product_data[asin] = product
    
    # Process vector results
    for rank, product in enumerate(vector_results, start=1):
        asin = product['parent_asin']
        rrf_scores[asin] = rrf_scores.get(asin, 0.0) + (1.0 / (k + rank))
        if asin not in product_data:
            product_data[asin] = product
    
    # Sort by RRF score (descending)
    sorted_asins = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
    
    # Build final ranked list
    ranked_products = [product_data[asin] for asin in sorted_asins]
    
    return ranked_products


def rrf_search_products(
    client: weaviate.WeaviateClient,
    query: str,
    collection_name: str = "AmazonProducts",
    min_price: Optional[float] = None,
    max_price: Optional[float] = None,
    min_rating: Optional[float] = None,
    category: Optional[str] = None,
    k: int = 60,
    fetch_limit: int = 100,
    final_limit: int = 10,
    **kwargs
) -> List[Dict[str, Any]]:
    """
    Search products using Reciprocal Rank Fusion (BM25 + Vector).
    
    Combines keyword-based BM25 search with semantic vector search
    for improved retrieval quality.
    
    Optional keyword arguments (passed via **kwargs):
        rerank (bool): If True, apply cross-encoder reranking after RRF.
        rerank_model (str): HuggingFace model name for the cross-encoder.
        rerank_candidates (int): Number of top RRF candidates to rerank (default 20).
    
    Args:
        client: Weaviate client instance
        query: Search query string
        collection_name: Name of the products collection
        min_price: Minimum price filter
        max_price: Maximum price filter
        min_rating: Minimum rating filter
        category: Category filter
        k: RRF constant (default 60)
        fetch_limit: Number of results to fetch from each search method
        final_limit: Final number of results to return after fusion
    
    Returns:
        List of products ranked by RRF score
    """
    filters = {k: v for k, v in {'min_price': min_price, 'max_price': max_price, 
                                  'min_rating': min_rating, 'category': category}.items() if v is not None}
    logger.debug(f"RRF search: query='{query}', filters={filters}, k={k}")
    
    try:
        # Fetch results from both search methods
        bm25_results = bm25_search_with_filters(
            client=client,
            query=query,
            collection_name=collection_name,
            min_price=min_price,
            max_price=max_price,
            min_rating=min_rating,
            category=category,
            limit=fetch_limit
        )
        
        vector_results = vector_search_with_filters(
            client=client,
            query=query,
            collection_name=collection_name,
            min_price=min_price,
            max_price=max_price,
            min_rating=min_rating,
            category=category,
            limit=fetch_limit
        )
        
        logger.debug(f"RRF fusion: BM25={len(bm25_results)}, Vector={len(vector_results)}")
        
        # Apply RRF fusion
        merged_results = reciprocal_rank_fusion(bm25_results, vector_results, k=k)
        
        # Optional cross-encoder reranking on top-N candidates
        rerank_enabled = kwargs.get('rerank', False)
        rerank_model = kwargs.get('rerank_model', None)
        rerank_candidates = kwargs.get('rerank_candidates', 20)
        
        if rerank_enabled and len(merged_results) > 1:
            try:
                from .reranker import rerank_products
                rerank_kwargs = {'query': query, 'products': merged_results[:rerank_candidates], 'top_k': final_limit}
                if rerank_model:
                    rerank_kwargs['model_name'] = rerank_model
                merged_results = rerank_products(**rerank_kwargs) + merged_results[rerank_candidates:]
                logger.debug(f"Cross-encoder reranking applied on top-{rerank_candidates} candidates")
            except ImportError:
                logger.warning("sentence-transformers not installed; skipping reranking")
            except Exception as e:
                logger.warning(f"Reranking failed, using RRF order: {e}")
        
        # Return top N results
        results = merged_results[:final_limit]
        logger.info(f"RRF search completed: query='{query[:50]}{'...' if len(query) > 50 else ''}' -> {len(results)} results (fused from {len(merged_results)} unique)")
        return results
    except Exception as e:
        logger.error(f"RRF search failed: query='{query}', error={e}")
        raise


# ============================================================================
# Backward Compatibility Aliases
# ============================================================================

# Maintain backward compatibility with old function names
search_products = bm25_search_products
apply_filters = bm25_search_with_filters
