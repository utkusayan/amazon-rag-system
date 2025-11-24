"""
Data loading utilities for Amazon Reviews dataset.
"""
import json
from typing import Dict, List, Tuple
from pathlib import Path


def load_sampled_data(
    products_file: Path,
    reviews_file: Path
) -> Tuple[List[Dict], List[Dict], Dict[str, Dict], Dict[str, List[Dict]]]:
    """
    Load sampled products and reviews from JSONL files.
    
    Args:
        products_file: Path to sampled products JSONL file
        reviews_file: Path to sampled reviews JSONL file
    
    Returns:
        tuple: (products_list, reviews_list, product_dict, reviews_dict)
    """
    if not products_file.exists() or not reviews_file.exists():
        raise FileNotFoundError(
            "Sampled data files not found. Please run data filtering first."
        )
    
    print("Loading sampled data from files...")
    
    # Load products
    products_list = []
    with open(products_file, 'r', encoding='utf-8') as f:
        for line in f:
            products_list.append(json.loads(line.strip()))
    print(f"✓ Loaded {len(products_list):,} products")
    
    # Load reviews
    reviews_list = []
    with open(reviews_file, 'r', encoding='utf-8') as f:
        for line in f:
            reviews_list.append(json.loads(line.strip()))
    print(f"✓ Loaded {len(reviews_list):,} reviews")
    
    # Build lookup dictionaries
    print("\nBuilding lookup dictionaries...")
    
    # Product dictionary: parent_asin -> product
    product_dict = {p['parent_asin']: p for p in products_list}
    print(f"✓ Built product_dict with {len(product_dict):,} entries")
    
    # Reviews dictionary: parent_asin -> list of reviews
    reviews_dict = {}
    for review in reviews_list:
        parent_asin = review['parent_asin']
        if parent_asin not in reviews_dict:
            reviews_dict[parent_asin] = []
        reviews_dict[parent_asin].append(review)
    print(f"✓ Built reviews_dict with {len(reviews_dict):,} parent_asins")
    
    print("\n✓ Data loading complete!")
    return products_list, reviews_list, product_dict, reviews_dict


def get_product(parent_asin: str, product_dict: Dict[str, Dict]) -> Dict:
    """
    Get a product by parent_asin.
    
    Args:
        parent_asin: The parent_asin to lookup
        product_dict: Dictionary mapping parent_asin to product
    
    Returns:
        dict: Product data or None if not found
    """
    return product_dict.get(parent_asin)


def get_product_reviews(parent_asin: str, reviews_dict: Dict[str, List[Dict]]) -> List[Dict]:
    """
    Get all reviews for a product.
    
    Args:
        parent_asin: The parent_asin to lookup
        reviews_dict: Dictionary mapping parent_asin to list of reviews
    
    Returns:
        list: List of reviews or empty list if no reviews found
    """
    return reviews_dict.get(parent_asin, [])


def get_top_reviews(
    parent_asin: str,
    reviews_dict: Dict[str, List[Dict]],
    top_n: int = 5,
    sort_by: str = 'helpful_vote'
) -> List[Dict]:
    """
    Get top N reviews for a product, sorted by a criterion.
    
    Args:
        parent_asin: The parent_asin to lookup
        reviews_dict: Dictionary mapping parent_asin to list of reviews
        top_n: Number of top reviews to return
        sort_by: Field to sort by ('helpful_vote', 'rating', 'timestamp')
    
    Returns:
        list: Top N reviews
    """
    reviews = reviews_dict.get(parent_asin, [])
    if not reviews:
        return []
    
    # Sort reviews
    sorted_reviews = sorted(
        reviews,
        key=lambda r: r.get(sort_by, 0),
        reverse=True
    )
    return sorted_reviews[:top_n]


def save_filtered_data(
    filtered_products: List[Dict],
    filtered_reviews: List[Dict],
    products_file: Path,
    reviews_file: Path,
    info_file: Path,
    filter_config: Dict,
    products_processed: int,
    reviews_processed: int,
    products_with_reviews: int,
    products_without_reviews: int
) -> None:
    """
    Save filtered datasets to disk.
    
    Args:
        filtered_products: List of filtered products
        filtered_reviews: List of filtered reviews
        products_file: Output path for products
        reviews_file: Output path for reviews
        info_file: Output path for sampling metadata
        filter_config: Dictionary of filter criteria used
        products_processed: Total product lines processed
        reviews_processed: Total review lines processed
        products_with_reviews: Count of products with reviews
        products_without_reviews: Count of products without reviews
    """
    from datetime import datetime
    
    print("Saving filtered datasets...")
    
    # Save products
    with open(products_file, 'w', encoding='utf-8') as f:
        for product in filtered_products:
            f.write(json.dumps(product) + '\n')
    print(f"✓ Saved {len(filtered_products):,} products to {products_file}")
    
    # Save reviews
    with open(reviews_file, 'w', encoding='utf-8') as f:
        for review in filtered_reviews:
            f.write(json.dumps(review) + '\n')
    print(f"✓ Saved {len(filtered_reviews):,} reviews to {reviews_file}")
    
    # Calculate verified purchases
    verified_count = sum(1 for r in filtered_reviews if r.get('verified_purchase'))
    
    # Save sampling metadata
    sampling_info = {
        'created_date': datetime.now().isoformat(),
        'filters_applied': filter_config,
        'statistics': {
            'product_count': len(filtered_products),
            'review_count': len(filtered_reviews),
            'avg_reviews_per_product': len(filtered_reviews) / len(filtered_products) if filtered_products else 0,
            'products_with_reviews': products_with_reviews,
            'products_without_reviews': products_without_reviews,
            'verified_purchase_percentage': 100 * verified_count / len(filtered_reviews) if filtered_reviews else 0
        },
        'lines_processed': {
            'products': products_processed,
            'reviews': reviews_processed
        }
    }
    
    with open(info_file, 'w', encoding='utf-8') as f:
        json.dump(sampling_info, f, indent=2)
    print(f"✓ Saved sampling metadata to {info_file}")
    
    print("\n✓ All files saved successfully!")
