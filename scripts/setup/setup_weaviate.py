"""
Main script to set up Weaviate collections and load data.
This script creates Weaviate schema and loads the filtered data.

Features:
- Checkpoint/resume for interrupted loads
- Rate limit handling with exponential backoff
- Progress tracking with ETA
- Cost estimation for OpenAI embeddings

Usage:
    python scripts/2_setup_weaviate.py              # Full setup with resume
    python scripts/2_setup_weaviate.py --fresh      # Fresh start (clear checkpoints)
    python scripts/2_setup_weaviate.py --status     # Check loading status
    python scripts/2_setup_weaviate.py --products   # Load products only
    python scripts/2_setup_weaviate.py --reviews    # Load reviews only
"""
import sys
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'src'))

from config.config import (
    SAMPLED_PRODUCTS_FILE, SAMPLED_REVIEWS_FILE,
    WEAVIATE_CONFIG, PRODUCTS_COLLECTION, REVIEWS_COLLECTION,
    LOADING_CONFIG
)
from data_processing import load_sampled_data
from weaviate_setup import (
    connect_to_weaviate,
    setup_weaviate_collections,
    load_products_to_weaviate,
    load_reviews_to_weaviate,
    validate_loaded_data,
    clear_checkpoints,
    get_loading_status
)


def show_status():
    """Show current loading status from checkpoints."""
    print("="*80)
    print("LOADING STATUS")
    print("="*80)
    
    for collection in [PRODUCTS_COLLECTION, REVIEWS_COLLECTION]:
        status = get_loading_status(collection)
        if status:
            print(f"\n{collection}:")
            print(f"  Last index: {status.get('last_index', 0):,}")
            print(f"  Loaded: {status.get('loaded_count', 0):,}")
            print(f"  Failed: {status.get('failed_count', 0)}")
            print(f"  Last checkpoint: {status.get('timestamp', 'N/A')}")
        else:
            print(f"\n{collection}: No checkpoint (not started or completed)")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='Set up Weaviate and load data')
    parser.add_argument('--fresh', action='store_true', help='Clear checkpoints and start fresh')
    parser.add_argument('--status', action='store_true', help='Show loading status only')
    parser.add_argument('--products', action='store_true', help='Load products only')
    parser.add_argument('--reviews', action='store_true', help='Load reviews only')
    parser.add_argument('--skip-schema', action='store_true', help='Skip schema creation (use existing)')
    args = parser.parse_args()
    
    # Status check only
    if args.status:
        show_status()
        return
    
    print("="*80)
    print("WEAVIATE SETUP AND DATA LOADING")
    print("="*80)
    
    # Clear checkpoints if fresh start requested
    if args.fresh:
        print("\n⚠️  Clearing checkpoints for fresh start...")
        clear_checkpoints()
    
    # Determine what to load
    load_products = not args.reviews  # Load products unless --reviews only
    load_reviews = not args.products  # Load reviews unless --products only
    
    # Step 1: Connect to Weaviate
    print("\n" + "="*80)
    print("STEP 1: CONNECTING TO WEAVIATE")
    print("="*80)
    
    client = connect_to_weaviate(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    # Step 2: Set up collections (unless skipped)
    if not args.skip_schema:
        print("\n" + "="*80)
        print("STEP 2: SETTING UP COLLECTIONS")
        print("="*80)
        
        setup_weaviate_collections(client)
    else:
        print("\n" + "="*80)
        print("STEP 2: SKIPPING SCHEMA CREATION (using existing)")
        print("="*80)
    
    # Step 3: Load sampled data
    print("\n" + "="*80)
    print("STEP 3: LOADING SAMPLED DATA FROM FILES")
    print("="*80)
    
    products_list, reviews_list, product_dict, reviews_dict = load_sampled_data(
        products_file=SAMPLED_PRODUCTS_FILE,
        reviews_file=SAMPLED_REVIEWS_FILE
    )
    
    product_stats = None
    review_stats = None
    
    # Step 4: Load products to Weaviate
    if load_products:
        print("\n" + "="*80)
        print("STEP 4: LOADING PRODUCTS TO WEAVIATE")
        print("="*80)
        
        product_config = LOADING_CONFIG['products']
        product_stats = load_products_to_weaviate(
            client=client,
            products=products_list,
            collection_name=PRODUCTS_COLLECTION,
            batch_size=product_config['batch_size'],
            concurrent_requests=product_config['concurrent_requests'],
            checkpoint_interval=product_config['checkpoint_interval'],
            resume_from_checkpoint=LOADING_CONFIG['resume_from_checkpoint'],
            max_retries=product_config['max_retries']
        )
    
    # Step 5: Load reviews to Weaviate
    if load_reviews:
        print("\n" + "="*80)
        print("STEP 5: LOADING REVIEWS TO WEAVIATE")
        print("="*80)
        
        review_config = LOADING_CONFIG['reviews']
        review_stats = load_reviews_to_weaviate(
            client=client,
            reviews=reviews_list,
            collection_name=REVIEWS_COLLECTION,
            batch_size=review_config['batch_size'],
            concurrent_requests=review_config['concurrent_requests'],
            checkpoint_interval=review_config['checkpoint_interval'],
            resume_from_checkpoint=LOADING_CONFIG['resume_from_checkpoint'],
            max_retries=review_config['max_retries'],
            rate_limit_delay=review_config['rate_limit_delay']
        )
    
    # Step 6: Validate loaded data
    print("\n" + "="*80)
    print("STEP 6: VALIDATING LOADED DATA")
    print("="*80)
    
    validate_loaded_data(
        client=client,
        products_collection=PRODUCTS_COLLECTION,
        reviews_collection=REVIEWS_COLLECTION
    )
    
    # Close connection
    client.close()
    
    print("\n" + "="*80)
    print("WEAVIATE SETUP COMPLETE!")
    print("="*80)
    print(f"\nCollections:")
    print(f"  - {PRODUCTS_COLLECTION}")
    print(f"  - {REVIEWS_COLLECTION}")
    
    if product_stats:
        print(f"\nProducts loaded: {product_stats['loaded']:,}")
        print(f"  Time: {product_stats['elapsed_seconds']/60:.1f} minutes")
    
    if review_stats:
        print(f"\nReviews loaded: {review_stats['loaded']:,}")
        print(f"  Time: {review_stats['elapsed_seconds']/60:.1f} minutes")
        print(f"  Rate: {review_stats['rate_per_second']:.1f} reviews/second")


if __name__ == "__main__":
    main()
