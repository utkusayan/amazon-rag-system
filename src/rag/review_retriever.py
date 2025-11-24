"""
Review retrieval module for RAG system.
Retrieves and ranks customer reviews for products.
"""
import warnings
import weaviate
from weaviate.classes.query import Filter
from typing import List, Dict, Optional, Any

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
    
    # Convert to list and sort
    review_list = []
    for obj in result.objects:
        review = {
            'parent_asin': obj.properties.get('parent_asin'),
            'rating': obj.properties.get('rating'),
            'text': obj.properties.get('text', ''),
            'review_title': obj.properties.get('review_title', ''),
            'verified_purchase': obj.properties.get('verified_purchase'),
            'helpful_vote': obj.properties.get('helpful_vote', 0),
            'timestamp': obj.properties.get('timestamp', 0),
        }
        review_list.append(review)
    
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
    
    review_list = []
    for obj in result.objects:
        review = {
            'parent_asin': obj.properties.get('parent_asin'),
            'rating': obj.properties.get('rating'),
            'text': obj.properties.get('text', ''),
            'review_title': obj.properties.get('review_title', ''),
            'verified_purchase': obj.properties.get('verified_purchase'),
            'helpful_vote': obj.properties.get('helpful_vote', 0),
            'timestamp': obj.properties.get('timestamp', 0),
        }
        review_list.append(review)
    
    return review_list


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
    
    # Combine and convert
    review_list = []
    
    for obj in high_result.objects:
        review = {
            'parent_asin': obj.properties.get('parent_asin'),
            'rating': obj.properties.get('rating'),
            'text': obj.properties.get('text', ''),
            'review_title': obj.properties.get('review_title', ''),
            'verified_purchase': obj.properties.get('verified_purchase'),
            'helpful_vote': obj.properties.get('helpful_vote', 0),
            'timestamp': obj.properties.get('timestamp', 0),
        }
        review_list.append(review)
    
    for obj in low_result.objects:
        review = {
            'parent_asin': obj.properties.get('parent_asin'),
            'rating': obj.properties.get('rating'),
            'text': obj.properties.get('text', ''),
            'review_title': obj.properties.get('review_title', ''),
            'verified_purchase': obj.properties.get('verified_purchase'),
            'helpful_vote': obj.properties.get('helpful_vote', 0),
            'timestamp': obj.properties.get('timestamp', 0),
        }
        review_list.append(review)
    
    # Sort by helpful votes
    review_list.sort(key=lambda x: -x['helpful_vote'])
    
    return review_list[:limit]
