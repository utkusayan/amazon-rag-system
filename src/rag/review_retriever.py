"""
Review retrieval module for RAG system.
Retrieves and ranks customer reviews for products.
"""
import logging
import warnings
import weaviate
from weaviate.classes.query import Filter
from typing import List, Dict, Optional, Any, Tuple

# Module logger
logger = logging.getLogger(__name__)

# Suppress specific deprecation warning about boolean conversion
warnings.filterwarnings(
    'ignore',
    message='.*Expected an int, got a boolean.*',
    category=DeprecationWarning
)


def get_top_reviews(
    client: weaviate.WeaviateClient,
    parent_asin: str,
    collection_name: str = "AmazonReviews",
    limit: int = 5,
    verified_only: bool = True
) -> List[Dict[str, Any]]:
    """
    Get top reviews for a product, sorted by helpful_vote -> rating -> timestamp.
    
    Args:
        client: Weaviate client instance
        parent_asin: Product parent ASIN
        collection_name: Name of the reviews collection
        limit: Maximum number of reviews to return
        verified_only: Only return verified purchase reviews
    
    Returns:
        List of review dictionaries
    """
    reviews = client.collections.get(collection_name)
    
    # Build filter
    filter_condition = Filter.by_property("parent_asin").equal(parent_asin)
    
    if verified_only:
        filter_condition = filter_condition & Filter.by_property("verified_purchase").equal(True)
    
    # Fetch reviews (Weaviate doesn't support multi-field sorting in query,
    # so we fetch more and sort in Python)
    result = reviews.query.fetch_objects(
        filters=filter_condition,
        limit=limit * 3  # Fetch more to sort properly
    )
    
    # Convert to list using helper and sort
    review_list = [_convert_review_object(obj, use_title_alias=True) for obj in result.objects]
    
    # Sort by helpful_vote (desc), then rating (desc), then timestamp (desc)
    review_list.sort(
        key=lambda x: (
            -x['helpful_vote'],
            -x['rating'],
            -x['timestamp']
        )
    )
    
    return review_list[:limit]


def get_reviews_by_rating(
    client: weaviate.WeaviateClient,
    parent_asin: str,
    min_rating: float = 4.0,
    collection_name: str = "AmazonReviews",
    limit: int = 10
) -> List[Dict[str, Any]]:
    """
    Get reviews for a product filtered by minimum rating.
    
    Args:
        client: Weaviate client instance
        parent_asin: Product parent ASIN
        min_rating: Minimum rating threshold
        collection_name: Name of the reviews collection
        limit: Maximum number of reviews
    
    Returns:
        List of review dictionaries
    """
    reviews = client.collections.get(collection_name)
    
    result = reviews.query.fetch_objects(
        filters=Filter.by_property("parent_asin").equal(parent_asin)
        & Filter.by_property("rating").greater_or_equal(min_rating)
        & Filter.by_property("verified_purchase").equal(True),
        limit=limit
    )
    
    # Convert to list using helper
    return [_convert_review_object(obj, use_title_alias=True) for obj in result.objects]


def get_review_summary(
    client: weaviate.WeaviateClient,
    parent_asin: str,
    collection_name: str = "AmazonReviews"
) -> Dict[str, Any]:
    """
    Get summary statistics for product reviews.
    
    Args:
        client: Weaviate client instance
        parent_asin: Product parent ASIN
        collection_name: Name of the reviews collection
    
    Returns:
        Dictionary with review statistics
    """
    from weaviate.classes.aggregate import Metrics
    
    reviews = client.collections.get(collection_name)
    
    # Get aggregated statistics
    agg_result = reviews.aggregate.over_all(
        filters=Filter.by_property("parent_asin").equal(parent_asin),
        total_count=True,
        return_metrics=[
            Metrics("rating").number(mean=True, maximum=True, minimum=True),
            Metrics("helpful_vote").number(mean=True, maximum=True)
        ]
    )
    
    summary = {
        'total_reviews': agg_result.total_count,
        'average_rating': 0.0,
        'min_rating': 0.0,
        'max_rating': 0.0,
        'avg_helpful_votes': 0.0,
        'max_helpful_votes': 0
    }
    
    if agg_result.properties:
        rating_metrics = agg_result.properties.get('rating')
        helpful_metrics = agg_result.properties.get('helpful_vote')
        
        if rating_metrics:
            summary['average_rating'] = rating_metrics.mean
            summary['min_rating'] = rating_metrics.minimum
            summary['max_rating'] = rating_metrics.maximum
        
        if helpful_metrics:
            summary['avg_helpful_votes'] = helpful_metrics.mean
            summary['max_helpful_votes'] = helpful_metrics.maximum
    
    return summary


def filter_reviews(
    reviews: List[Dict[str, Any]],
    min_text_length: int = 50,
    max_text_length: Optional[int] = None
) -> List[Dict[str, Any]]:
    """
    Filter reviews by text length.
    
    Args:
        reviews: List of review dictionaries
        min_text_length: Minimum text length in characters
        max_text_length: Maximum text length in characters (optional)
    
    Returns:
        Filtered list of reviews
    """
    filtered = []
    
    for review in reviews:
        text_len = len(review.get('text', ''))
        
        if text_len < min_text_length:
            continue
        
        if max_text_length and text_len > max_text_length:
            continue
        
        filtered.append(review)
    
    return filtered


def get_diverse_reviews(
    client: weaviate.WeaviateClient,
    parent_asin: str,
    collection_name: str = "AmazonReviews",
    limit: int = 5
) -> List[Dict[str, Any]]:
    """
    Get diverse reviews across different rating levels.
    Returns mix of high, medium, and low ratings.
    
    Args:
        client: Weaviate client instance
        parent_asin: Product parent ASIN
        collection_name: Name of the reviews collection
        limit: Total number of reviews to return
    
    Returns:
        List of diverse review dictionaries
    """
    reviews = client.collections.get(collection_name)
    
    # Get high ratings (4-5 stars)
    high_result = reviews.query.fetch_objects(
        filters=Filter.by_property("parent_asin").equal(parent_asin)
        & Filter.by_property("rating").greater_or_equal(4.0)
        & Filter.by_property("verified_purchase").equal(True),
        limit=limit // 2 + 1
    )
    
    # Get medium/low ratings (1-3 stars)
    low_result = reviews.query.fetch_objects(
        filters=Filter.by_property("parent_asin").equal(parent_asin)
        & Filter.by_property("rating").less_than(4.0)
        & Filter.by_property("verified_purchase").equal(True),
        limit=limit // 2
    )
    
    # Combine and convert using helper
    review_list = [_convert_review_object(obj, use_title_alias=True) for obj in high_result.objects]
    review_list.extend([_convert_review_object(obj, use_title_alias=True) for obj in low_result.objects])
    
    # Sort by helpful votes
    review_list.sort(key=lambda x: -x['helpful_vote'])
    
    return review_list[:limit]


# ============================================================================
# Helper Functions
# ============================================================================

def _convert_review_object(obj, use_title_alias: bool = False) -> Dict[str, Any]:
    """
    Convert Weaviate review object to dictionary.
    
    Args:
        obj: Weaviate object
        use_title_alias: If True, use 'review_title' key instead of 'title'
                        (for backward compatibility with older functions)
    
    Returns:
        Review dictionary
    """
    title_key = 'review_title' if use_title_alias else 'title'
    return {
        'parent_asin': obj.properties.get('parent_asin'),
        'asin': obj.properties.get('asin'),
        'rating': obj.properties.get('rating'),
        'text': obj.properties.get('text', ''),
        title_key: obj.properties.get('title', ''),
        'verified_purchase': obj.properties.get('verified_purchase'),
        'helpful_vote': obj.properties.get('helpful_vote', 0),
        'timestamp': obj.properties.get('timestamp', 0),
        'user_id': obj.properties.get('user_id'),
    }


# ============================================================================
# Experience & Aspect-Based BM25 Search (Reviews have NO vectorization)
# ============================================================================

# IMPORTANT: AmazonReviews collection has NO vector embeddings!
# All semantic/vector search functions below will FAIL.
# Use bm25_search_reviews() or enhanced_bm25_search_reviews() instead.

# Aspect keywords mapping for BM25 search expansion
EXPERIENCE_ASPECT_KEYWORDS = {
    'comfort': ['comfortable', 'comfy', 'soft', 'cushion', 'padding', 'support', 'cozy', 'snug', 'hurt', 'pain', 'ache'],
    'fit': ['fit', 'fits', 'fitting', 'size', 'sizing', 'tight', 'loose', 'snug', 'roomy', 'true to size', 'runs small', 'runs large', 'runs big', 'narrow', 'wide'],
    'durability': ['durable', 'durability', 'lasting', 'sturdy', 'quality', 'well made', 'fell apart', 'broke', 'worn out', 'holds up', 'tear', 'rip'],
    'style': ['style', 'stylish', 'look', 'looks', 'beautiful', 'cute', 'elegant', 'fashion', 'pretty', 'ugly', 'design', 'color', 'colour'],
    'value': ['value', 'price', 'worth', 'money', 'cheap', 'expensive', 'affordable', 'overpriced', 'bargain', 'deal'],
    'material': ['material', 'fabric', 'leather', 'cotton', 'synthetic', 'quality', 'texture', 'soft', 'rough', 'thin', 'thick', 'breathable'],
    'waterproof': ['waterproof', 'water resistant', 'water proof', 'rain', 'wet', 'moisture', 'dry'],
    'warmth': ['warm', 'warmth', 'cold', 'winter', 'insulated', 'insulation', 'cozy', 'freezing', 'hot'],
}


def enhanced_bm25_search_reviews(
    client: weaviate.WeaviateClient,
    query: str,
    aspect: Optional[str] = None,
    collection_name: str = "AmazonReviews",
    limit: int = 10,
    min_rating: Optional[float] = None,
    verified_only: bool = False
) -> List[Dict[str, Any]]:
    """
    Enhanced BM25 search for reviews with automatic aspect keyword expansion.
    
    This is the PRIMARY search method for reviews since they have NO vectorization.
    Automatically expands queries with relevant aspect keywords for better recall.
    
    Args:
        client: Weaviate client instance
        query: Search query string
        aspect: Optional aspect to expand keywords ('comfort', 'fit', 'durability', etc.)
        collection_name: Name of the reviews collection
        limit: Maximum number of results to return
        min_rating: Optional minimum rating filter
        verified_only: Only return verified purchase reviews
    
    Returns:
        List of review dictionaries sorted by BM25 relevance
    """
    logger.debug(f"Enhanced BM25 review search: query='{query[:50]}', aspect={aspect}")
    
    # Expand query with aspect keywords
    expanded_query = query
    if aspect and aspect.lower() in EXPERIENCE_ASPECT_KEYWORDS:
        aspect_terms = EXPERIENCE_ASPECT_KEYWORDS[aspect.lower()][:5]  # Top 5 keywords
        expanded_query = f"{query} {' '.join(aspect_terms)}"
        logger.debug(f"Query expanded with aspect '{aspect}': {expanded_query[:80]}...")
    
    reviews = client.collections.get(collection_name)
    
    # Build filter conditions
    filters = []
    
    if min_rating is not None:
        filters.append(Filter.by_property("rating").greater_or_equal(min_rating))
    
    if verified_only:
        filters.append(Filter.by_property("verified_purchase").equal(True))
    
    # Combine filters
    combined_filter = None
    if filters:
        combined_filter = filters[0]
        for f in filters[1:]:
            combined_filter = combined_filter & f
    
    # BM25 keyword search
    if combined_filter:
        result = reviews.query.bm25(
            query=expanded_query,
            filters=combined_filter,
            limit=limit
        )
    else:
        result = reviews.query.bm25(
            query=expanded_query,
            limit=limit
        )
    
    results = [_convert_review_object(obj) for obj in result.objects]
    logger.info(f"Enhanced BM25 search: '{query[:30]}' -> {len(results)} reviews")
    return results


def search_reviews_for_experience(
    client: weaviate.WeaviateClient,
    query: str,
    collection_name: str = "AmazonReviews",
    limit: int = 15,
    min_rating: Optional[float] = None,
    return_unique_products: bool = True
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Search reviews for experience-based queries and return unique product ASINs.
    
    This function is designed for queries like:
    - "Is this comfortable for all day wear?"
    - "Does it run small?"
    - "What do customers think about the quality?"
    
    Returns reviews AND the unique product ASINs mentioned, enabling
    reverse lookup to get product details.
    
    Args:
        client: Weaviate client instance
        query: Experience-based query
        collection_name: Name of the reviews collection
        limit: Maximum reviews to return
        min_rating: Optional minimum rating filter
        return_unique_products: If True, extract unique parent_asins
    
    Returns:
        Tuple of (reviews_list, unique_parent_asins_list)
    """
    logger.info(f"Experience search: '{query[:50]}'")
    
    # Detect aspects in query
    query_lower = query.lower()
    detected_aspects = []
    for aspect, keywords in EXPERIENCE_ASPECT_KEYWORDS.items():
        if any(kw in query_lower for kw in keywords):
            detected_aspects.append(aspect)
    
    # Search with detected aspect or without
    primary_aspect = detected_aspects[0] if detected_aspects else None
    
    reviews = enhanced_bm25_search_reviews(
        client=client,
        query=query,
        aspect=primary_aspect,
        collection_name=collection_name,
        limit=limit,
        min_rating=min_rating,
        verified_only=True  # Experience queries benefit from verified reviews
    )
    
    # Extract unique product ASINs
    unique_asins = []
    if return_unique_products:
        seen_asins = set()
        for review in reviews:
            asin = review.get('parent_asin')
            if asin and asin not in seen_asins:
                seen_asins.add(asin)
                unique_asins.append(asin)
    
    logger.info(f"Experience search found {len(reviews)} reviews from {len(unique_asins)} unique products")
    return reviews, unique_asins


def search_reviews_by_aspect_bm25(
    client: weaviate.WeaviateClient,
    aspect: str,
    additional_query: str = "",
    collection_name: str = "AmazonReviews",
    limit: int = 15,
    min_rating: Optional[float] = None
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Search reviews focusing on a specific product aspect using BM25.
    
    Use this for aspect-specific queries like:
    - "comfortable shoes"
    - "durable material"
    - "true to size fit"
    
    Args:
        client: Weaviate client instance
        aspect: Aspect name ('comfort', 'fit', 'durability', 'style', 'value', 'material')
        additional_query: Additional search terms to combine with aspect
        collection_name: Name of the reviews collection
        limit: Maximum results
        min_rating: Optional minimum rating filter
    
    Returns:
        Tuple of (reviews_list, unique_parent_asins_list)
    """
    logger.info(f"Aspect search: aspect='{aspect}', additional='{additional_query[:30]}'")
    
    # Get aspect keywords
    aspect_lower = aspect.lower()
    if aspect_lower in EXPERIENCE_ASPECT_KEYWORDS:
        keywords = EXPERIENCE_ASPECT_KEYWORDS[aspect_lower]
        base_query = ' '.join(keywords[:7])  # Top 7 keywords
    else:
        base_query = aspect
    
    # Combine with additional query
    full_query = f"{additional_query} {base_query}".strip()
    
    reviews = bm25_search_reviews(
        client=client,
        query=full_query,
        collection_name=collection_name,
        limit=limit,
        min_rating=min_rating,
        verified_only=True
    )
    
    # Extract unique product ASINs
    seen_asins = set()
    unique_asins = []
    for review in reviews:
        asin = review.get('parent_asin')
        if asin and asin not in seen_asins:
            seen_asins.add(asin)
            unique_asins.append(asin)
    
    logger.info(f"Aspect search '{aspect}' found {len(reviews)} reviews from {len(unique_asins)} products")
    return reviews, unique_asins


# ============================================================================
# Vector Semantic Search Functions (DEPRECATED - Reviews have NO vectors!)
# ============================================================================

# WARNING: These functions will FAIL because AmazonReviews has no vectorization!
# They are kept for reference but should NOT be used.
# Use enhanced_bm25_search_reviews() or search_reviews_for_experience() instead.

def vector_search_reviews(
    client: weaviate.WeaviateClient,
    query: str,
    collection_name: str = "AmazonReviews",
    limit: int = 10,
    parent_asin: Optional[str] = None,
    min_rating: Optional[float] = None,
    verified_only: bool = False
) -> List[Dict[str, Any]]:
    """
    DEPRECATED: Search reviews using vector semantic search.
    
    WARNING: This function will FAIL because AmazonReviews collection
    has NO vector embeddings (Configure.Vectorizer.none() was used).
    
    Use instead:
    - enhanced_bm25_search_reviews() for general review search
    - search_reviews_for_experience() for experience-based queries
    - search_reviews_by_aspect_bm25() for aspect-specific queries
    
    Original docstring:
    Finds reviews semantically similar to the query, useful for:
    - Finding reviews discussing specific aspects ("comfortable", "durable")
    - Answering experience-based questions ("does it run small?")
    - Discovering sentiment patterns across products
    
    Args:
        client: Weaviate client instance
        query: Search query string (semantic search on title + text)
        collection_name: Name of the reviews collection
        limit: Maximum number of results to return
        parent_asin: Optional filter for specific product
        min_rating: Optional minimum rating filter
        verified_only: Only return verified purchase reviews
    
    Returns:
        List of review dictionaries sorted by semantic similarity
    
    Raises:
        Exception: Will fail because collection has no vectorization
    """
    logger.debug(f"Review vector search: query='{query[:50]}', parent_asin={parent_asin}")
    
    try:
        reviews = client.collections.get(collection_name)
        
        # Build filter conditions
        filters = []
        
        if parent_asin:
            filters.append(Filter.by_property("parent_asin").equal(parent_asin))
        
        if min_rating is not None:
            filters.append(Filter.by_property("rating").greater_or_equal(min_rating))
        
        if verified_only:
            filters.append(Filter.by_property("verified_purchase").equal(True))
        
        # Combine filters
        combined_filter = None
        if filters:
            combined_filter = filters[0]
            for f in filters[1:]:
                combined_filter = combined_filter & f
        
        # Vector semantic search
        if combined_filter:
            result = reviews.query.near_text(
                query=query,
                filters=combined_filter,
                limit=limit
            )
        else:
            result = reviews.query.near_text(
                query=query,
                limit=limit
            )
        
        # Convert to list of dictionaries
        results = [_convert_review_object(obj) for obj in result.objects]
        logger.info(f"Review vector search: '{query[:30]}{'...' if len(query) > 30 else ''}' -> {len(results)} reviews")
        return results
    except Exception as e:
        logger.error(f"Review vector search failed: query='{query}', error={e}")
        raise


def bm25_search_reviews(
    client: weaviate.WeaviateClient,
    query: str,
    collection_name: str = "AmazonReviews",
    limit: int = 10,
    parent_asin: Optional[str] = None,
    min_rating: Optional[float] = None,
    verified_only: bool = False
) -> List[Dict[str, Any]]:
    """
    Search reviews using BM25 keyword search.
    
    Finds reviews containing exact keywords, useful for:
    - Finding specific product mentions
    - Searching for exact phrases
    - Technical term matching
    
    Args:
        client: Weaviate client instance
        query: Search query string (keyword search on title + text)
        collection_name: Name of the reviews collection
        limit: Maximum number of results to return
        parent_asin: Optional filter for specific product
        min_rating: Optional minimum rating filter
        verified_only: Only return verified purchase reviews
    
    Returns:
        List of review dictionaries sorted by BM25 relevance
    """
    reviews = client.collections.get(collection_name)
    
    # Build filter conditions
    filters = []
    
    if parent_asin:
        filters.append(Filter.by_property("parent_asin").equal(parent_asin))
    
    if min_rating is not None:
        filters.append(Filter.by_property("rating").greater_or_equal(min_rating))
    
    if verified_only:
        filters.append(Filter.by_property("verified_purchase").equal(True))
    
    # Combine filters
    combined_filter = None
    if filters:
        combined_filter = filters[0]
        for f in filters[1:]:
            combined_filter = combined_filter & f
    
    # BM25 keyword search
    if combined_filter:
        result = reviews.query.bm25(
            query=query,
            filters=combined_filter,
            limit=limit
        )
    else:
        result = reviews.query.bm25(
            query=query,
            limit=limit
        )
    
    # Convert to list of dictionaries
    return [_convert_review_object(obj) for obj in result.objects]


def rrf_search_reviews(
    client: weaviate.WeaviateClient,
    query: str,
    collection_name: str = "AmazonReviews",
    parent_asin: Optional[str] = None,
    min_rating: Optional[float] = None,
    verified_only: bool = False,
    k: int = 60,
    fetch_limit: int = 50,
    final_limit: int = 10
) -> List[Dict[str, Any]]:
    """
    DEPRECATED: Search reviews using Reciprocal Rank Fusion (BM25 + Vector).
    
    WARNING: This function will FAIL because AmazonReviews collection
    has NO vector embeddings. The vector_search_reviews() call will fail.
    
    Use instead:
    - enhanced_bm25_search_reviews() for general review search
    - search_reviews_for_experience() for experience-based queries
    
    This function is kept for backward compatibility but will raise an error.
    
    Args:
        client: Weaviate client instance
        query: Search query string
        collection_name: Name of the reviews collection
        parent_asin: Optional filter for specific product
        min_rating: Optional minimum rating filter
        verified_only: Only return verified purchase reviews
        k: RRF constant (default 60)
        fetch_limit: Number of results to fetch from each search method
        final_limit: Final number of results to return after fusion
    
    Returns:
        List of reviews ranked by RRF score
    
    Raises:
        Exception: Will fail because collection has no vectorization
    """
    # Fetch results from both search methods
    bm25_results = bm25_search_reviews(
        client=client,
        query=query,
        collection_name=collection_name,
        parent_asin=parent_asin,
        min_rating=min_rating,
        verified_only=verified_only,
        limit=fetch_limit
    )
    
    vector_results = vector_search_reviews(
        client=client,
        query=query,
        collection_name=collection_name,
        parent_asin=parent_asin,
        min_rating=min_rating,
        verified_only=verified_only,
        limit=fetch_limit
    )
    
    # RRF fusion
    rrf_scores = {}
    review_data = {}
    
    # Process BM25 results
    for rank, review in enumerate(bm25_results, start=1):
        # Create unique ID from parent_asin + user_id + timestamp
        review_id = f"{review['parent_asin']}_{review.get('user_id', '')}_{review['timestamp']}"
        rrf_scores[review_id] = rrf_scores.get(review_id, 0.0) + (1.0 / (k + rank))
        if review_id not in review_data:
            review_data[review_id] = review
    
    # Process vector results
    for rank, review in enumerate(vector_results, start=1):
        review_id = f"{review['parent_asin']}_{review.get('user_id', '')}_{review['timestamp']}"
        rrf_scores[review_id] = rrf_scores.get(review_id, 0.0) + (1.0 / (k + rank))
        if review_id not in review_data:
            review_data[review_id] = review
    
    # Sort by RRF score (descending)
    sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
    
    # Build final ranked list
    return [review_data[rid] for rid in sorted_ids[:final_limit]]


# ============================================================================
# Aspect-Based Search Functions
# ============================================================================

# Common product aspects for clothing/shoes/jewelry
ASPECT_KEYWORDS = {
    'comfort': ['comfortable', 'comfy', 'soft', 'cushion', 'padding', 'support', 'cozy', 'snug'],
    'fit': ['fit', 'fits', 'fitting', 'size', 'sizing', 'tight', 'loose', 'snug', 'roomy', 'true to size', 'runs small', 'runs large', 'runs big'],
    'durability': ['durable', 'durability', 'lasting', 'sturdy', 'quality', 'well made', 'fell apart', 'broke', 'worn out', 'holds up'],
    'style': ['style', 'stylish', 'look', 'looks', 'beautiful', 'cute', 'elegant', 'fashion', 'pretty', 'ugly', 'design'],
    'value': ['value', 'price', 'worth', 'money', 'cheap', 'expensive', 'affordable', 'overpriced', 'bargain', 'deal'],
    'material': ['material', 'fabric', 'leather', 'cotton', 'synthetic', 'quality', 'texture', 'soft', 'rough', 'thin', 'thick'],
    'color': ['color', 'colour', 'shade', 'bright', 'faded', 'vibrant', 'dull', 'matches', 'picture'],
    'shipping': ['shipping', 'delivery', 'arrived', 'package', 'packaging', 'fast', 'slow', 'damaged'],
}


def search_reviews_by_aspect(
    client: weaviate.WeaviateClient,
    aspect: str,
    parent_asin: Optional[str] = None,
    collection_name: str = "AmazonReviews",
    limit: int = 10,
    use_semantic: bool = True
) -> List[Dict[str, Any]]:
    """
    Search reviews focusing on a specific product aspect.
    
    NOTE: use_semantic parameter is IGNORED because reviews have no vectorization.
    This function now always uses BM25 keyword search.
    
    For better results, use search_reviews_by_aspect_bm25() instead.
    
    Args:
        client: Weaviate client instance
        aspect: Aspect name ('comfort', 'fit', 'durability', 'style', 'value', 'material', 'color', 'shipping')
        parent_asin: Optional filter for specific product
        collection_name: Name of the reviews collection
        limit: Maximum number of results
        use_semantic: IGNORED - Always uses BM25 (reviews have no vectors)
    
    Returns:
        List of reviews discussing the specified aspect
    """
    # Get aspect keywords from new expanded mapping
    aspect_lower = aspect.lower()
    if aspect_lower in EXPERIENCE_ASPECT_KEYWORDS:
        keywords = EXPERIENCE_ASPECT_KEYWORDS[aspect_lower]
    elif aspect_lower in ASPECT_KEYWORDS:
        keywords = ASPECT_KEYWORDS.get(aspect_lower, [aspect_lower])
    else:
        keywords = [aspect_lower]
    
    # Always use BM25 (semantic search won't work - no vectors!)
    keyword_query = ' '.join(keywords[:7])  # Use top 7 keywords
    
    logger.debug(f"Aspect search '{aspect}' using BM25 with query: {keyword_query}")
    
    return bm25_search_reviews(
        client=client,
        query=keyword_query,
        collection_name=collection_name,
        parent_asin=parent_asin,
        limit=limit
    )


def get_aspect_summary(
    client: weaviate.WeaviateClient,
    parent_asin: str,
    aspects: Optional[List[str]] = None,
    collection_name: str = "AmazonReviews",
    reviews_per_aspect: int = 5
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Get review summaries organized by aspect for a product.
    
    Useful for building comprehensive product analysis showing
    what customers say about different aspects.
    
    Args:
        client: Weaviate client instance
        parent_asin: Product parent ASIN
        aspects: List of aspects to analyze (default: all common aspects)
        collection_name: Name of the reviews collection
        reviews_per_aspect: Number of reviews per aspect
    
    Returns:
        Dictionary mapping aspect names to relevant reviews
    """
    if aspects is None:
        aspects = ['comfort', 'fit', 'durability', 'style', 'value', 'material']
    
    aspect_reviews = {}
    
    for aspect in aspects:
        reviews = search_reviews_by_aspect(
            client=client,
            aspect=aspect,
            parent_asin=parent_asin,
            collection_name=collection_name,
            limit=reviews_per_aspect
        )
        aspect_reviews[aspect] = reviews
    
    return aspect_reviews


# ============================================================================
# Cross-Product Comparison Functions
# ============================================================================

def compare_products_by_reviews(
    client: weaviate.WeaviateClient,
    product_asins: List[str],
    query: str,
    collection_name: str = "AmazonReviews",
    reviews_per_product: int = 5
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Compare multiple products based on semantic review search.
    
    Finds reviews for each product that are relevant to a specific query,
    enabling side-by-side comparison of customer experiences.
    
    Args:
        client: Weaviate client instance
        product_asins: List of product ASINs to compare
        query: Search query (e.g., "comfortable for all day wear")
        collection_name: Name of the reviews collection
        reviews_per_product: Number of reviews per product
    
    Returns:
        Dictionary mapping ASIN to relevant reviews
    """
    comparison = {}
    
    for asin in product_asins:
        reviews = vector_search_reviews(
            client=client,
            query=query,
            collection_name=collection_name,
            parent_asin=asin,
            limit=reviews_per_product
        )
        comparison[asin] = reviews
    
    return comparison


# ============================================================================
# Smart Context Selection for LLM
# ============================================================================

def get_smart_reviews_for_context(
    client: weaviate.WeaviateClient,
    query: str,
    parent_asin: str,
    collection_name: str = "AmazonReviews",
    max_reviews: int = 5,
    max_chars_per_review: int = 300,
    diversity_weight: float = 0.3
) -> List[Dict[str, Any]]:
    """
    Get optimally selected reviews for LLM context.
    
    Balances:
    - BM25 keyword relevance to query (semantic search not available)
    - Review helpfulness (helpful_vote)
    - Rating diversity (mix of positive and negative)
    - Information density (longer, substantive reviews)
    
    Note: Uses BM25 instead of semantic search because reviews have no vectorization.
    
    Args:
        client: Weaviate client instance
        query: User's query for relevance matching
        parent_asin: Product parent ASIN
        collection_name: Name of the reviews collection
        max_reviews: Maximum reviews to return
        max_chars_per_review: Truncate review text to this length
        diversity_weight: Weight for rating diversity (0-1)
    
    Returns:
        List of optimally selected reviews for LLM context
    """
    # Get BM25-relevant reviews (semantic search not available - no vectors!)
    bm25_relevant_reviews = bm25_search_reviews(
        client=client,
        query=query,
        collection_name=collection_name,
        parent_asin=parent_asin,
        limit=max_reviews * 3  # Fetch more for selection
    )
    
    # Get top helpful reviews
    helpful_reviews = get_top_reviews(
        client=client,
        parent_asin=parent_asin,
        collection_name=collection_name,
        limit=max_reviews * 2
    )
    
    # Combine and deduplicate
    all_reviews = {}
    
    for i, review in enumerate(bm25_relevant_reviews):
        review_id = f"{review['parent_asin']}_{review.get('user_id', '')}_{review['timestamp']}"
        if review_id not in all_reviews:
            review['_bm25_rank'] = i + 1
            review['_helpful_rank'] = 999
            all_reviews[review_id] = review
    
    for i, review in enumerate(helpful_reviews):
        review_id = f"{review['parent_asin']}_{review.get('user_id', '')}_{review['timestamp']}"
        if review_id in all_reviews:
            all_reviews[review_id]['_helpful_rank'] = i + 1
        else:
            review['_bm25_rank'] = 999
            review['_helpful_rank'] = i + 1
            all_reviews[review_id] = review
    
    # Score each review
    for review_id, review in all_reviews.items():
        # Lower rank = better
        bm25_score = 1.0 / (review['_bm25_rank'] + 1)
        helpful_score = 1.0 / (review['_helpful_rank'] + 1)
        
        # Bonus for substantive reviews (50-500 chars optimal)
        text_len = len(review.get('text', ''))
        if 50 <= text_len <= 500:
            length_bonus = 0.2
        elif text_len > 500:
            length_bonus = 0.1
        else:
            length_bonus = 0.0
        
        # Combined score
        review['_score'] = bm25_score * 0.5 + helpful_score * 0.3 + length_bonus
    
    # Sort by score
    sorted_reviews = sorted(all_reviews.values(), key=lambda x: -x['_score'])
    
    # Select with diversity (ensure mix of ratings if possible)
    selected = []
    has_positive = False  # 4-5 stars
    has_negative = False  # 1-3 stars
    
    for review in sorted_reviews:
        if len(selected) >= max_reviews:
            break
        
        rating = review.get('rating', 3)
        is_positive = rating >= 4
        
        # Diversity check
        if diversity_weight > 0:
            if len(selected) > 0 and len(selected) < max_reviews - 1:
                # Try to include both positive and negative
                if is_positive and has_positive and not has_negative:
                    # Skip positive if we already have one and no negative yet
                    continue
                if not is_positive and has_negative and not has_positive:
                    # Skip negative if we already have one and no positive yet
                    continue
        
        # Clean up internal scores
        clean_review = {k: v for k, v in review.items() if not k.startswith('_')}
        
        # Truncate text
        if clean_review.get('text') and len(clean_review['text']) > max_chars_per_review:
            clean_review['text'] = clean_review['text'][:max_chars_per_review] + '...'
        
        selected.append(clean_review)
        
        if is_positive:
            has_positive = True
        else:
            has_negative = True
    
    return selected


# ============================================================================
# Composite Review Scoring & High-Value Selection
# ============================================================================

def score_review(
    review: Dict[str, Any],
    query: str = "",
    weights: Optional[Dict[str, float]] = None,
) -> float:
    """
    Compute a composite quality score for a single review.

    Signals:
        - helpfulness: normalized helpful_vote count
        - recency: exponential decay from most recent timestamp
        - length: reward medium-length reviews (50-500 chars)
        - verified: bonus for verified purchases
        - query_overlap: Jaccard similarity of query tokens vs review tokens

    Args:
        review: Review dictionary.
        query: User query (for term-overlap scoring).
        weights: Override default signal weights.

    Returns:
        Float score in [0, 1] range.
    """
    import time as _time

    w = weights or {
        "helpfulness": 0.25,
        "recency": 0.15,
        "length": 0.10,
        "verified": 0.15,
        "query_overlap": 0.35,
    }

    # --- helpfulness (0-1) ---
    helpful = review.get("helpful_vote", 0)
    helpfulness = min(helpful / 10.0, 1.0)

    # --- recency (0-1) ---
    ts = review.get("timestamp", 0)
    now_ts = int(_time.time())
    age_days = max((now_ts - ts) / 86400.0, 0) if ts else 3650
    # Half-life of ~365 days
    recency = 2.0 ** (-age_days / 365.0)

    # --- length (0-1) ---
    text_len = len(review.get("text", ""))
    if 50 <= text_len <= 500:
        length_score = 1.0
    elif text_len > 500:
        length_score = 0.7
    elif text_len > 20:
        length_score = 0.3
    else:
        length_score = 0.0

    # --- verified (0 or 1) ---
    verified = 1.0 if review.get("verified_purchase") else 0.5

    # --- query term overlap (Jaccard 0-1) ---
    overlap = 0.0
    if query:
        query_tokens = set(query.lower().split())
        review_text = review.get("text", "") + " " + review.get("title", "") + " " + review.get("review_title", "")
        review_tokens = set(review_text.lower().split())
        if query_tokens and review_tokens:
            intersection = query_tokens & review_tokens
            union = query_tokens | review_tokens
            overlap = len(intersection) / len(union) if union else 0.0

    score = (
        w["helpfulness"] * helpfulness
        + w["recency"] * recency
        + w["length"] * length_score
        + w["verified"] * verified
        + w["query_overlap"] * overlap
    )
    return round(min(score, 1.0), 4)


def select_high_value_reviews(
    reviews: List[Dict[str, Any]],
    query: str = "",
    max_reviews: int = 5,
    weights: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """
    Select the highest-value reviews using composite scoring.

    Each review is scored with ``score_review`` and the top-K are returned,
    sorted by descending composite score.

    Args:
        reviews: Candidate review list.
        query: User query for relevance scoring.
        max_reviews: Maximum reviews to return.
        weights: Override default scoring weights.

    Returns:
        Top-K reviews sorted by composite score.
    """
    if not reviews:
        return []

    scored = []
    for r in reviews:
        s = score_review(r, query=query, weights=weights)
        scored.append((s, r))

    scored.sort(key=lambda x: x[0], reverse=True)

    result = [r for _, r in scored[:max_reviews]]
    logger.debug(
        f"Selected {len(result)} high-value reviews from {len(reviews)} candidates "
        f"(top score={scored[0][0]:.3f})"
    )
    return result
