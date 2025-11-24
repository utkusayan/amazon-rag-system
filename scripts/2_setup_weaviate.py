"""
Main script to set up Weaviate collections and load data.
This script creates Weaviate schema and loads the filtered data.
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'src'))

from config.config import (
    SAMPLED_PRODUCTS_FILE, SAMPLED_REVIEWS_FILE,
    WEAVIATE_CONFIG, PRODUCTS_COLLECTION, REVIEWS_COLLECTION,
    BATCH_CONFIG
)
from data_processing import load_sampled_data
from weaviate_setup import (
    connect_to_weaviate,
    setup_weaviate_collections,
    load_products_to_weaviate,
    load_reviews_to_weaviate,
    validate_loaded_data
)


def main():
    """Main execution function."""
    print("="*80)
    print("WEAVIATE SETUP AND DATA LOADING")
    print("="*80)
    
    # Step 1: Connect to Weaviate
    print("\n" + "="*80)
    print("STEP 1: CONNECTING TO WEAVIATE")
    print("="*80)
    
    client = connect_to_weaviate(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    # Step 2: Set up collections
    print("\n" + "="*80)
    print("STEP 2: SETTING UP COLLECTIONS")
    print("="*80)
    
    setup_weaviate_collections(client)
    
    # Step 3: Load sampled data
    print("\n" + "="*80)
    print("STEP 3: LOADING SAMPLED DATA")
    print("="*80)
    
    products_list, reviews_list, product_dict, reviews_dict = load_sampled_data(
        products_file=SAMPLED_PRODUCTS_FILE,
        reviews_file=SAMPLED_REVIEWS_FILE
    )
    
    # Step 4: Load products to Weaviate
    print("\n" + "="*80)
    print("STEP 4: LOADING PRODUCTS TO WEAVIATE")
    print("="*80)
    
    load_products_to_weaviate(
        client=client,
        products=products_list,
        collection_name=PRODUCTS_COLLECTION,
        batch_size=BATCH_CONFIG['batch_size'],
        concurrent_requests=BATCH_CONFIG['concurrent_requests']
    )
    
    # Step 5: Load reviews to Weaviate
    print("\n" + "="*80)
    print("STEP 5: LOADING REVIEWS TO WEAVIATE")
    print("="*80)
    
    load_reviews_to_weaviate(
        client=client,
        reviews=reviews_list,
        collection_name=REVIEWS_COLLECTION,
        batch_size=BATCH_CONFIG['batch_size'],
        concurrent_requests=BATCH_CONFIG['concurrent_requests']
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
    print(f"\nCollections created:")
    print(f"  - {PRODUCTS_COLLECTION}")
    print(f"  - {REVIEWS_COLLECTION}")
    print(f"\nData loaded:")
    print(f"  - {len(products_list):,} products")
    print(f"  - {len(reviews_list):,} reviews")


if __name__ == "__main__":
    main()
