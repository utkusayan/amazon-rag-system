"""
Main script to filter and prepare Amazon Reviews data.
This script implements the data filtering pipeline from the notebook.
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'src'))

from config.config import (
    PRODUCTS_FILE, REVIEWS_FILE,
    SAMPLED_PRODUCTS_FILE, SAMPLED_REVIEWS_FILE, SAMPLING_INFO_FILE,
    FILTER_CONFIG
)
from data_processing import (
    filter_products_from_file,
    filter_reviews_from_file,
    validate_consistency,
    calculate_and_print_statistics,
    save_filtered_data
)


def main():
    """Main execution function."""
    print("="*80)
    print("AMAZON REVIEWS DATA FILTERING PIPELINE")
    print("="*80)
    
    # Step 1: Filter products
    print("\n" + "="*80)
    print("STEP 1: FILTERING PRODUCTS")
    print("="*80)
    
    filtered_products, parent_asin_set, products_processed = filter_products_from_file(
        filepath=str(PRODUCTS_FILE),
        max_products=FILTER_CONFIG['max_products'],
        min_rating_count=FILTER_CONFIG['min_rating_count'],
        min_avg_rating=FILTER_CONFIG['min_avg_rating'],
        min_price=FILTER_CONFIG['min_price'],
        max_price=FILTER_CONFIG['max_price']
    )
    
    # Step 2: Filter reviews
    print("\n" + "="*80)
    print("STEP 2: FILTERING REVIEWS")
    print("="*80)
    
    filtered_reviews, reviews_processed = filter_reviews_from_file(
        filepath=str(REVIEWS_FILE),
        parent_asin_set=parent_asin_set,
        verified_only=FILTER_CONFIG['verified_only'],
        min_text_length=FILTER_CONFIG['min_text_length']
    )
    
    # Step 3: Validate consistency
    products_with_reviews, products_without_reviews = validate_consistency(
        filtered_products=filtered_products,
        filtered_reviews=filtered_reviews,
        parent_asin_set=parent_asin_set
    )
    
    # Step 4: Calculate statistics
    print("\n")
    calculate_and_print_statistics(
        filtered_products=filtered_products,
        filtered_reviews=filtered_reviews,
        parent_asin_set=parent_asin_set,
        products_with_reviews=products_with_reviews,
        products_without_reviews=products_without_reviews
    )
    
    # Step 5: Save filtered data
    print("\n")
    save_filtered_data(
        filtered_products=filtered_products,
        filtered_reviews=filtered_reviews,
        products_file=SAMPLED_PRODUCTS_FILE,
        reviews_file=SAMPLED_REVIEWS_FILE,
        info_file=SAMPLING_INFO_FILE,
        filter_config=FILTER_CONFIG,
        products_processed=products_processed,
        reviews_processed=reviews_processed,
        products_with_reviews=len(products_with_reviews),
        products_without_reviews=len(products_without_reviews)
    )
    
    print("\n" + "="*80)
    print("DATA FILTERING COMPLETE!")
    print("="*80)
    print(f"\nFiltered data saved to:")
    print(f"  Products: {SAMPLED_PRODUCTS_FILE}")
    print(f"  Reviews: {SAMPLED_REVIEWS_FILE}")
    print(f"  Metadata: {SAMPLING_INFO_FILE}")


if __name__ == "__main__":
    main()
