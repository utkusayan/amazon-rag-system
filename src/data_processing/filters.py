"""
Data filtering module for Amazon Reviews dataset.
Implements streaming filters for products and reviews.
"""
import json
from typing import Tuple, Set, List, Dict


def filter_products_from_file(
    filepath: str,
    max_products: int = 10000,
    min_rating_count: int = 20,
    min_avg_rating: float = 3.0,
    min_price: float = 5.0,
    max_price: float = 500.0
) -> Tuple[List[Dict], Set[str], int]:
    """
    Filter products from a JSONL file based on quality criteria.
    
    Args:
        filepath: Path to the product metadata JSONL file
        max_products: Maximum number of products to sample
        min_rating_count: Minimum number of ratings required
        min_avg_rating: Minimum average rating required
        min_price: Minimum price (to filter out errors)
        max_price: Maximum price (to filter out extreme outliers)
    
    Returns:
        tuple: (filtered_products_list, parent_asin_set, total_lines_processed)
    """
    filtered_products = []
    parent_asin_set = set()
    total_lines = 0
    skipped_reasons = {
        'no_parent_asin': 0,
        'no_title': 0,
        'low_rating_count': 0,
        'low_rating': 0,
        'no_price': 0,
        'price_out_of_range': 0
    }
    
    print(f"Filtering products with criteria:")
    print(f"  - Min rating count: {min_rating_count}")
    print(f"  - Min average rating: {min_avg_rating}")
    print(f"  - Price range: ${min_price} - ${max_price}")
    print(f"  - Max products: {max_products}")
    print(f"\nProcessing...")
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            total_lines += 1
            
            # Progress indicator every 100k lines
            if total_lines % 100000 == 0:
                print(f"  Processed {total_lines:,} lines, found {len(filtered_products):,} valid products...")
            
            # Stop if we've reached max products
            if len(filtered_products) >= max_products:
                break
            
            try:
                product = json.loads(line.strip())
            except json.JSONDecodeError:
                continue
            
            # Apply filters
            parent_asin = product.get('parent_asin')
            if not parent_asin:
                skipped_reasons['no_parent_asin'] += 1
                continue
            
            if not product.get('title'):
                skipped_reasons['no_title'] += 1
                continue
            
            rating_number = product.get('rating_number', 0)
            if rating_number < min_rating_count:
                skipped_reasons['low_rating_count'] += 1
                continue
            
            average_rating = product.get('average_rating', 0)
            if average_rating < min_avg_rating:
                skipped_reasons['low_rating'] += 1
                continue
            
            price = product.get('price')
            if price is None:
                skipped_reasons['no_price'] += 1
                continue
            
            if price < min_price or price > max_price:
                skipped_reasons['price_out_of_range'] += 1
                continue
            
            # Product passes all filters
            filtered_products.append(product)
            parent_asin_set.add(parent_asin)
    
    print(f"\nFiltering complete!")
    print(f"  Total lines processed: {total_lines:,}")
    print(f"  Products selected: {len(filtered_products):,}")
    print(f"\nSkipped reasons:")
    for reason, count in skipped_reasons.items():
        print(f"  {reason}: {count:,}")
    
    return filtered_products, parent_asin_set, total_lines


def filter_reviews_from_file(
    filepath: str,
    parent_asin_set: Set[str],
    verified_only: bool = True,
    min_text_length: int = 50
) -> Tuple[List[Dict], int]:
    """
    Filter reviews that match the selected products.
    
    Args:
        filepath: Path to the reviews JSONL file
        parent_asin_set: Set of valid parent_asin values from filtered products
        verified_only: If True, only include verified purchases
        min_text_length: Minimum review text length in characters
    
    Returns:
        tuple: (filtered_reviews_list, total_lines_scanned)
    """
    filtered_reviews = []
    total_lines = 0
    skipped_reasons = {
        'no_parent_asin': 0,
        'asin_not_in_set': 0,
        'not_verified': 0,
        'text_too_short': 0
    }
    
    print(f"Filtering reviews with criteria:")
    print(f"  - Matching {len(parent_asin_set):,} products")
    print(f"  - Verified purchases only: {verified_only}")
    print(f"  - Min text length: {min_text_length} chars")
    print(f"\nProcessing...")
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            total_lines += 1
            
            # Progress indicator every 500k lines
            if total_lines % 500000 == 0:
                print(f"  Processed {total_lines:,} lines, found {len(filtered_reviews):,} matching reviews...")
            
            try:
                review = json.loads(line.strip())
            except json.JSONDecodeError:
                continue
            
            # Apply filters
            parent_asin = review.get('parent_asin')
            if not parent_asin:
                skipped_reasons['no_parent_asin'] += 1
                continue
            
            if parent_asin not in parent_asin_set:
                skipped_reasons['asin_not_in_set'] += 1
                continue
            
            if verified_only and not review.get('verified_purchase', False):
                skipped_reasons['not_verified'] += 1
                continue
            
            text = review.get('text', '')
            if len(text) < min_text_length:
                skipped_reasons['text_too_short'] += 1
                continue
            
            # Review passes all filters
            filtered_reviews.append(review)
    
    print(f"\nFiltering complete!")
    print(f"  Total lines scanned: {total_lines:,}")
    print(f"  Reviews selected: {len(filtered_reviews):,}")
    print(f"\nSkipped reasons:")
    for reason, count in skipped_reasons.items():
        print(f"  {reason}: {count:,}")
    
    return filtered_reviews, total_lines


def validate_consistency(
    filtered_products: List[Dict],
    filtered_reviews: List[Dict],
    parent_asin_set: Set[str]
) -> Tuple[Set[str], Set[str]]:
    """
    Validate ASIN consistency between products and reviews.
    
    Args:
        filtered_products: List of filtered products
        filtered_reviews: List of filtered reviews
        parent_asin_set: Set of parent_asins from products
    
    Returns:
        tuple: (products_with_reviews, products_without_reviews)
    """
    print("\n" + "="*80)
    print("CONSISTENCY VALIDATION")
    print("="*80)
    
    # Check all review parent_asins exist in products
    review_asins = set(r['parent_asin'] for r in filtered_reviews)
    orphaned_asins = review_asins - parent_asin_set
    
    print(f"\nUnique parent_asins in products: {len(parent_asin_set):,}")
    print(f"Unique parent_asins in reviews: {len(review_asins):,}")
    print(f"Orphaned reviews (no matching product): {len(orphaned_asins):,}")
    
    if len(orphaned_asins) == 0:
        print("✓ All reviews have matching products!")
    else:
        print(f"✗ WARNING: {len(orphaned_asins)} parent_asins in reviews have no matching product")
    
    # Find products with no reviews
    products_with_reviews = parent_asin_set & review_asins
    products_without_reviews = parent_asin_set - review_asins
    
    print(f"\nProducts with reviews: {len(products_with_reviews):,}")
    print(f"Products without reviews: {len(products_without_reviews):,}")
    
    assert len(orphaned_asins) == 0, "Consistency check failed: orphaned reviews found!"
    print("\n✓ Consistency validation passed!")
    
    return products_with_reviews, products_without_reviews
