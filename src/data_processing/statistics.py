"""
Statistics calculation for Amazon Reviews dataset.
"""
import numpy as np
from typing import List, Dict
from collections import Counter


def calculate_and_print_statistics(
    filtered_products: List[Dict],
    filtered_reviews: List[Dict],
    parent_asin_set: set,
    products_with_reviews: set,
    products_without_reviews: set
) -> None:
    """
    Calculate and display comprehensive dataset statistics.
    
    Args:
        filtered_products: List of filtered products
        filtered_reviews: List of filtered reviews
        parent_asin_set: Set of parent_asins from products
        products_with_reviews: Set of parent_asins with reviews
        products_without_reviews: Set of parent_asins without reviews
    """
    print("="*80)
    print("DATASET STATISTICS")
    print("="*80)
    
    # Product statistics
    print("\n--- PRODUCTS ---")
    print(f"Total products: {len(filtered_products):,}")
    print(f"Unique parent_asins: {len(parent_asin_set):,}")
    
    avg_ratings = [p.get('average_rating', 0) for p in filtered_products]
    rating_counts = [p.get('rating_number', 0) for p in filtered_products]
    prices = [p.get('price', 0) for p in filtered_products]
    
    print(f"\nAverage rating: {np.mean(avg_ratings):.2f} (min: {min(avg_ratings):.1f}, max: {max(avg_ratings):.1f})")
    print(f"Rating count: {np.mean(rating_counts):.1f} (min: {min(rating_counts)}, max: {max(rating_counts)})")
    print(f"Price: ${np.mean(prices):.2f} (min: ${min(prices):.2f}, max: ${max(prices):.2f})")
    
    # Review statistics
    print("\n--- REVIEWS ---")
    print(f"Total reviews: {len(filtered_reviews):,}")
    print(f"Reviews per product (avg): {len(filtered_reviews) / len(filtered_products):.2f}")
    
    # Count reviews per product
    reviews_per_product = Counter(r['parent_asin'] for r in filtered_reviews)
    review_counts = list(reviews_per_product.values())
    
    print(f"Reviews per product (median): {np.median(review_counts):.0f}")
    print(f"Reviews per product (min): {min(review_counts)}")
    print(f"Reviews per product (max): {max(review_counts)}")
    
    verified_count = sum(1 for r in filtered_reviews if r.get('verified_purchase'))
    print(f"\nVerified purchases: {verified_count:,} ({100*verified_count/len(filtered_reviews):.1f}%)")
    
    ratings = [r.get('rating', 0) for r in filtered_reviews]
    print(f"Average review rating: {np.mean(ratings):.2f}")
    
    text_lengths = [len(r.get('text', '')) for r in filtered_reviews]
    print(f"Review text length (avg): {np.mean(text_lengths):.0f} chars")
    print(f"Review text length (median): {np.median(text_lengths):.0f} chars")
    
    # Coverage
    print("\n--- COVERAGE ---")
    print(f"Products with at least 1 review: {len(products_with_reviews):,} ({100*len(products_with_reviews)/len(filtered_products):.1f}%)")
    print(f"Products without reviews: {len(products_without_reviews):,} ({100*len(products_without_reviews)/len(filtered_products):.1f}%)")
