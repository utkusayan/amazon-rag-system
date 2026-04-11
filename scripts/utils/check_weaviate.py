"""
Script to check existing Weaviate data without reloading.
"""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'src'))

from weaviate_setup import connect_to_weaviate, validate_loaded_data
from config.config import WEAVIATE_CONFIG, PRODUCTS_COLLECTION, REVIEWS_COLLECTION


def main():
    """Check Weaviate data."""
    print("="*80)
    print("CHECKING WEAVIATE DATA")
    print("="*80)
    
    # Connect
    client = connect_to_weaviate(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    # Validate
    validate_loaded_data(
        client=client,
        products_collection=PRODUCTS_COLLECTION,
        reviews_collection=REVIEWS_COLLECTION
    )
    
    client.close()
    print("\n" + "="*80)
    print("CHECK COMPLETE!")
    print("="*80)


if __name__ == "__main__":
    main()
