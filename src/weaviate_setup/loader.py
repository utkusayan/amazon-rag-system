"""
Weaviate data loading utilities for Amazon Reviews dataset.
"""
import json
from typing import List, Dict
import weaviate
from weaviate.util import generate_uuid5
from tqdm import tqdm


def prepare_product_data(product: Dict) -> Dict:
    """
    Prepare product data for Weaviate insertion.
    
    Args:
        product: Raw product dictionary
    
    Returns:
        dict: Cleaned product data for Weaviate
    """
    # Concatenate features if it's a list
    features = product.get('features', [])
    if isinstance(features, list):
        features = ' '.join(str(f) for f in features if f)
    else:
        features = str(features) if features else ''
    
    # Concatenate description if it's a list
    description = product.get('description', [])
    if isinstance(description, list):
        description = ' '.join(str(d) for d in description if d)
    else:
        description = str(description) if description else ''
    
    # Convert details to JSON string
    details = product.get('details', {})
    details_str = json.dumps(details) if details else ''
    
    return {
        'parent_asin': product.get('parent_asin', ''),
        'title': product.get('title', ''),
        'average_rating': float(product.get('average_rating', 0)),
        'rating_number': int(product.get('rating_number', 0)),
        'price': float(product.get('price', 0)),
        'main_category': product.get('main_category', ''),
        'store': product.get('store', ''),
        'features': features,
        'description': description,
        'details': details_str,
    }


def prepare_review_data(review: Dict) -> Dict:
    """
    Prepare review data for Weaviate insertion.
    
    Args:
        review: Raw review dictionary
    
    Returns:
        dict: Cleaned review data for Weaviate
    """
    # Truncate very long review text
    text = review.get('text', '')
    if len(text) > 2000:
        text = text[:2000]
    
    return {
        'parent_asin': review.get('parent_asin', ''),
        'asin': review.get('asin', ''),
        'user_id': review.get('user_id', ''),
        'rating': float(review.get('rating', 0)),
        'title': review.get('title', ''),
        'text': text,
        'verified_purchase': bool(review.get('verified_purchase', False)),
        'helpful_vote': int(review.get('helpful_vote', 0)),
        'timestamp': int(review.get('timestamp', 0)),
    }


def load_products_to_weaviate(
    client: weaviate.WeaviateClient,
    products: List[Dict],
    collection_name: str = "AmazonProducts",
    batch_size: int = 100,
    concurrent_requests: int = 4
) -> None:
    """
    Load products into Weaviate collection.
    
    Args:
        client: Weaviate client instance
        products: List of product dictionaries
        collection_name: Name of the collection
        batch_size: Batch size for loading
        concurrent_requests: Number of concurrent requests
    """
    print(f"\n{'='*80}")
    print(f"LOADING PRODUCTS TO WEAVIATE")
    print(f"{'='*80}")
    print(f"Collection: {collection_name}")
    print(f"Total products: {len(products):,}")
    print(f"Batch size: {batch_size}, Concurrent requests: {concurrent_requests}")
    
    collection = client.collections.get(collection_name)
    
    with collection.batch.fixed_size(
        batch_size=batch_size,
        concurrent_requests=concurrent_requests
    ) as batch:
        for product in tqdm(products, desc="Loading products"):
            try:
                # Prepare product data
                product_data = prepare_product_data(product)
                
                # Generate UUID from parent_asin
                uuid = generate_uuid5(product_data['parent_asin'])
                
                # Add to batch
                batch.add_object(
                    properties=product_data,
                    uuid=uuid
                )
            except Exception as e:
                print(f"\nError loading product {product.get('parent_asin')}: {e}")
    
    print(f"\n✓ Products loaded successfully!")


def load_reviews_to_weaviate(
    client: weaviate.WeaviateClient,
    reviews: List[Dict],
    collection_name: str = "AmazonReviews",
    batch_size: int = 100,
    concurrent_requests: int = 4
) -> None:
    """
    Load reviews into Weaviate collection.
    
    Args:
        client: Weaviate client instance
        reviews: List of review dictionaries
        collection_name: Name of the collection
        batch_size: Batch size for loading
        concurrent_requests: Number of concurrent requests
    """
    print(f"\n{'='*80}")
    print(f"LOADING REVIEWS TO WEAVIATE")
    print(f"{'='*80}")
    print(f"Collection: {collection_name}")
    print(f"Total reviews: {len(reviews):,}")
    print(f"Batch size: {batch_size}, Concurrent requests: {concurrent_requests}")
    
    collection = client.collections.get(collection_name)
    
    with collection.batch.fixed_size(
        batch_size=batch_size,
        concurrent_requests=concurrent_requests
    ) as batch:
        for review in tqdm(reviews, desc="Loading reviews"):
            try:
                # Prepare review data
                review_data = prepare_review_data(review)
                
                # Generate UUID from parent_asin + user_id + timestamp
                uuid_str = f"{review_data['parent_asin']}_{review_data['user_id']}_{review_data['timestamp']}"
                uuid = generate_uuid5(uuid_str)
                
                # Add to batch
                batch.add_object(
                    properties=review_data,
                    uuid=uuid
                )
            except Exception as e:
                print(f"\nError loading review: {e}")
    
    print(f"\n✓ Reviews loaded successfully!")
