"""
Load ONLY PRODUCTS into Weaviate (with OpenAI vectorization).
Run this separately from reviews loading.

Usage:
    python scripts/load_products_only.py              # Resume from checkpoint
    python scripts/load_products_only.py --fresh      # Fresh start (recreate collection)
"""
import sys
import os
import json
import logging
import argparse
from pathlib import Path
from tqdm import tqdm
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import weaviate
from weaviate.classes.config import Property, DataType, Configure, VectorDistances
from weaviate.util import generate_uuid5

from config.config import (
    WEAVIATE_CONFIG,
    SAMPLED_PRODUCTS_FILE,
    PRODUCTS_COLLECTION
)
from src.weaviate_setup.connection import connect_to_weaviate

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

CHECKPOINT_DIR = Path(__file__).parent.parent.parent / 'data' / 'checkpoints'


def create_products_collection(client: weaviate.WeaviateClient, collection_name: str):
    """Create products collection with OpenAI vectorization."""
    if client.collections.exists(collection_name):
        logger.info(f"Deleting existing collection: {collection_name}")
        client.collections.delete(collection_name)
    
    logger.info(f"Creating collection: {collection_name} (with OpenAI vectorization)")
    
    client.collections.create(
        name=collection_name,
        vectorizer_config=Configure.Vectorizer.text2vec_openai(
            model="text-embedding-3-small"
        ),
        vector_index_config=Configure.VectorIndex.hnsw(
            distance_metric=VectorDistances.COSINE
        ),
        properties=[
            Property(name="parent_asin", data_type=DataType.TEXT, skip_vectorization=True),
            Property(name="title", data_type=DataType.TEXT, skip_vectorization=False),
            Property(name="average_rating", data_type=DataType.NUMBER),
            Property(name="rating_number", data_type=DataType.NUMBER),
            Property(name="price", data_type=DataType.NUMBER),
            Property(name="main_category", data_type=DataType.TEXT, skip_vectorization=True),
            Property(name="store", data_type=DataType.TEXT, skip_vectorization=True),
            Property(name="features", data_type=DataType.TEXT, skip_vectorization=False),
            Property(name="description", data_type=DataType.TEXT, skip_vectorization=False),
            Property(name="details", data_type=DataType.TEXT, skip_vectorization=True),
        ]
    )
    logger.info(f"✓ Collection '{collection_name}' created!")


def load_products(client: weaviate.WeaviateClient, products_file: Path, collection_name: str, batch_size: int = 50):
    """Load all products with checkpoint support and rate limit handling."""
    import time
    
    logger.info("=" * 70)
    logger.info("LOADING PRODUCTS")
    logger.info("=" * 70)
    
    # Count total
    with open(products_file, 'r', encoding='utf-8') as f:
        total = sum(1 for _ in f)
    logger.info(f"Total products to load: {total:,}")
    
    # Checkpoint
    checkpoint_file = CHECKPOINT_DIR / 'products_checkpoint.json'
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    
    start_index = 0
    loaded_so_far = 0
    if checkpoint_file.exists():
        with open(checkpoint_file) as f:
            checkpoint = json.load(f)
            start_index = checkpoint.get('last_index', 0)
            loaded_so_far = checkpoint.get('loaded', 0)
            if start_index > 0:
                logger.info(f"Resuming from checkpoint at index {start_index:,} ({loaded_so_far:,} already loaded)")
    
    collection = client.collections.get(collection_name)
    loaded = loaded_so_far
    failed = 0
    rate_limit_delay = 0.1  # Start with 100ms delay between batches
    
    # Use smaller batch size and single concurrent request to avoid rate limits
    with collection.batch.fixed_size(batch_size=batch_size, concurrent_requests=1) as batch:
        with open(products_file, 'r', encoding='utf-8') as f:
            for i, line in enumerate(tqdm(f, total=total, initial=start_index, desc="Loading products")):
                if i < start_index:
                    continue
                
                try:
                    product = json.loads(line)
                    
                    # Prepare data
                    features = product.get('features', [])
                    if isinstance(features, list):
                        features = ' '.join(str(f) for f in features if f)
                    
                    description = product.get('description', [])
                    if isinstance(description, list):
                        description = ' '.join(str(d) for d in description if d)
                    
                    details = product.get('details', {})
                    details_str = json.dumps(details) if details else ''
                    
                    product_data = {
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
                    
                    uuid = generate_uuid5(product_data['parent_asin'])
                    batch.add_object(properties=product_data, uuid=uuid)
                    loaded += 1
                    
                except Exception as e:
                    failed += 1
                    if failed <= 10:
                        logger.warning(f"Failed at index {i}: {e}")
                
                # Checkpoint every 5000
                if (i + 1) % 5000 == 0:
                    with open(checkpoint_file, 'w') as cf:
                        json.dump({'last_index': i + 1, 'loaded': loaded, 'failed': failed}, cf)
                    logger.info(f"Checkpoint: {i + 1:,}/{total:,} ({loaded:,} loaded, {failed} failed)")
                
                # Add small delay every batch to avoid rate limits
                if (i + 1) % batch_size == 0:
                    time.sleep(rate_limit_delay)
    
    # Remove checkpoint on success
    if checkpoint_file.exists():
        checkpoint_file.unlink()
    
    logger.info(f"✓ Products loaded: {loaded:,}, Failed: {failed}")
    return loaded, failed


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Load products into Weaviate')
    parser.add_argument('--fresh', action='store_true', help='Fresh start (recreate collection)')
    parser.add_argument('--batch-size', type=int, default=100, help='Batch size')
    args = parser.parse_args()
    
    start_time = datetime.now()
    
    print("=" * 70)
    print("PRODUCTS LOADER")
    print("=" * 70)
    print(f"Started at: {start_time}")
    print(f"Mode: {'FRESH (recreate collection)' if args.fresh else 'RESUME (use existing collection)'}")
    print()
    
    # Connect
    client = connect_to_weaviate(**WEAVIATE_CONFIG)
    
    try:
        # Create collection if fresh or doesn't exist
        if args.fresh or not client.collections.exists(PRODUCTS_COLLECTION):
            create_products_collection(client, PRODUCTS_COLLECTION)
        else:
            # Check current count
            products = client.collections.get(PRODUCTS_COLLECTION)
            count = products.aggregate.over_all(total_count=True).total_count
            logger.info(f"Collection '{PRODUCTS_COLLECTION}' exists with {count:,} products")
        
        # Load products
        products_loaded, products_failed = load_products(
            client, SAMPLED_PRODUCTS_FILE, PRODUCTS_COLLECTION, args.batch_size
        )
        
        # Verify
        products = client.collections.get(PRODUCTS_COLLECTION)
        final_count = products.aggregate.over_all(total_count=True).total_count
        
        end_time = datetime.now()
        elapsed = end_time - start_time
        
        print("\n" + "=" * 70)
        print("PRODUCTS LOADING COMPLETE!")
        print("=" * 70)
        print(f"Products in Weaviate: {final_count:,}")
        print(f"Total time: {elapsed}")
        print(f"Finished at: {end_time}")
        
    finally:
        client.close()


if __name__ == "__main__":
    main()
