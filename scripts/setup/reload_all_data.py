"""
Fresh reload of ALL data into Weaviate.
- Deletes existing collections
- Creates new collections (Products with OpenAI vectors, Reviews without vectors)
- Loads all products (50K) and reviews (9M)
"""
import sys
import os
import json
import logging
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
    SAMPLED_REVIEWS_FILE,
    PRODUCTS_COLLECTION,
    REVIEWS_COLLECTION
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


def create_reviews_collection(client: weaviate.WeaviateClient, collection_name: str):
    """Create reviews collection WITHOUT vectorization (BM25 only - much faster)."""
    if client.collections.exists(collection_name):
        logger.info(f"Deleting existing collection: {collection_name}")
        client.collections.delete(collection_name)
    
    logger.info(f"Creating collection: {collection_name} (NO vectorization - BM25 only)")
    
    client.collections.create(
        name=collection_name,
        vectorizer_config=Configure.Vectorizer.none(),
        properties=[
            Property(name="parent_asin", data_type=DataType.TEXT),
            Property(name="asin", data_type=DataType.TEXT),
            Property(name="user_id", data_type=DataType.TEXT),
            Property(name="rating", data_type=DataType.NUMBER),
            Property(name="title", data_type=DataType.TEXT),
            Property(name="text", data_type=DataType.TEXT),
            Property(name="verified_purchase", data_type=DataType.BOOL),
            Property(name="helpful_vote", data_type=DataType.NUMBER),
            Property(name="timestamp", data_type=DataType.NUMBER),
        ]
    )
    logger.info(f"✓ Collection '{collection_name}' created!")


def load_products(client: weaviate.WeaviateClient, products_file: Path, collection_name: str, batch_size: int = 100):
    """Load all products with checkpoint support."""
    logger.info("=" * 70)
    logger.info("LOADING PRODUCTS")
    logger.info("=" * 70)
    
    # Count total
    total = sum(1 for _ in open(products_file, 'r', encoding='utf-8'))
    logger.info(f"Total products to load: {total:,}")
    
    # Checkpoint
    checkpoint_file = CHECKPOINT_DIR / 'products_reload_checkpoint.json'
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    
    start_index = 0
    if checkpoint_file.exists():
        with open(checkpoint_file) as f:
            checkpoint = json.load(f)
            start_index = checkpoint.get('last_index', 0)
            if start_index > 0:
                logger.info(f"Resuming from checkpoint at index {start_index:,}")
    
    collection = client.collections.get(collection_name)
    loaded = 0
    failed = 0
    failed_items = []
    
    with collection.batch.fixed_size(batch_size=batch_size, concurrent_requests=2) as batch:
        with open(products_file, 'r', encoding='utf-8') as f:
            for i, line in enumerate(tqdm(f, total=total, desc="Loading products")):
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
                    failed_items.append(product.get('parent_asin', f'index_{i}'))
                    if failed <= 10:
                        logger.warning(f"Failed at index {i}: {e}")
                
                # Checkpoint every 5000
                if (i + 1) % 5000 == 0:
                    with open(checkpoint_file, 'w') as cf:
                        json.dump({'last_index': i + 1, 'loaded': loaded, 'failed': failed}, cf)
                    logger.info(f"Checkpoint: {i + 1:,}/{total:,} ({loaded:,} loaded, {failed} failed)")
    
    # Remove checkpoint on success
    if checkpoint_file.exists():
        checkpoint_file.unlink()
    
    logger.info(f"✓ Products loaded: {loaded:,}, Failed: {failed}")
    return loaded, failed


def load_reviews(client: weaviate.WeaviateClient, reviews_file: Path, collection_name: str, batch_size: int = 1000):
    """Load all reviews with checkpoint support."""
    logger.info("=" * 70)
    logger.info("LOADING REVIEWS")
    logger.info("=" * 70)
    
    # Count total
    logger.info("Counting reviews...")
    total = sum(1 for _ in open(reviews_file, 'r', encoding='utf-8'))
    logger.info(f"Total reviews to load: {total:,}")
    
    # Checkpoint
    checkpoint_file = CHECKPOINT_DIR / 'reviews_reload_checkpoint.json'
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    
    start_index = 0
    if checkpoint_file.exists():
        with open(checkpoint_file) as f:
            checkpoint = json.load(f)
            start_index = checkpoint.get('last_index', 0)
            if start_index > 0:
                logger.info(f"Resuming from checkpoint at index {start_index:,}")
    
    collection = client.collections.get(collection_name)
    loaded = 0
    failed = 0
    
    # Track unique UUIDs to avoid duplicates
    seen_uuids = set()
    
    with collection.batch.fixed_size(batch_size=batch_size, concurrent_requests=4) as batch:
        with open(reviews_file, 'r', encoding='utf-8') as f:
            for i, line in enumerate(tqdm(f, total=total, desc="Loading reviews")):
                if i < start_index:
                    continue
                
                try:
                    review = json.loads(line)
                    
                    text = review.get('text', '')
                    if len(text) > 2000:
                        text = text[:2000]
                    
                    review_data = {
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
                    
                    uuid_str = f"{review_data['parent_asin']}_{review_data['user_id']}_{review_data['timestamp']}"
                    
                    # Skip duplicates
                    if uuid_str in seen_uuids:
                        continue
                    seen_uuids.add(uuid_str)
                    
                    uuid = generate_uuid5(uuid_str)
                    batch.add_object(properties=review_data, uuid=uuid)
                    loaded += 1
                    
                except Exception as e:
                    failed += 1
                    if failed <= 10:
                        logger.warning(f"Failed at index {i}: {e}")
                
                # Checkpoint every 100K
                if (i + 1) % 100000 == 0:
                    with open(checkpoint_file, 'w') as cf:
                        json.dump({'last_index': i + 1, 'loaded': loaded, 'failed': failed}, cf)
                    logger.info(f"Checkpoint: {i + 1:,}/{total:,} ({loaded:,} loaded, {failed} failed)")
    
    # Remove checkpoint on success
    if checkpoint_file.exists():
        checkpoint_file.unlink()
    
    logger.info(f"✓ Reviews loaded: {loaded:,}, Failed: {failed}")
    return loaded, failed


def main():
    """Main function to reload all data."""
    start_time = datetime.now()
    
    print("=" * 70)
    print("FRESH RELOAD OF ALL DATA INTO WEAVIATE")
    print("=" * 70)
    print(f"Started at: {start_time}")
    print()
    
    # Connect
    client = connect_to_weaviate(**WEAVIATE_CONFIG)
    
    try:
        # Create collections
        print("\n" + "=" * 70)
        print("STEP 1: CREATING COLLECTIONS")
        print("=" * 70)
        create_products_collection(client, PRODUCTS_COLLECTION)
        create_reviews_collection(client, REVIEWS_COLLECTION)
        
        # Load products
        print("\n" + "=" * 70)
        print("STEP 2: LOADING PRODUCTS (with OpenAI vectorization)")
        print("=" * 70)
        products_loaded, products_failed = load_products(
            client, SAMPLED_PRODUCTS_FILE, PRODUCTS_COLLECTION
        )
        
        # Load reviews
        print("\n" + "=" * 70)
        print("STEP 3: LOADING REVIEWS (no vectorization - BM25 only)")
        print("=" * 70)
        reviews_loaded, reviews_failed = load_reviews(
            client, SAMPLED_REVIEWS_FILE, REVIEWS_COLLECTION
        )
        
        # Verify
        print("\n" + "=" * 70)
        print("STEP 4: VERIFYING LOADED DATA")
        print("=" * 70)
        
        products = client.collections.get(PRODUCTS_COLLECTION)
        p_count = products.aggregate.over_all(total_count=True).total_count
        
        reviews = client.collections.get(REVIEWS_COLLECTION)
        r_count = reviews.aggregate.over_all(total_count=True).total_count
        
        end_time = datetime.now()
        elapsed = end_time - start_time
        
        print("\n" + "=" * 70)
        print("RELOAD COMPLETE!")
        print("=" * 70)
        print(f"\nProducts in Weaviate: {p_count:,}")
        print(f"Reviews in Weaviate:  {r_count:,}")
        print(f"\nTotal time: {elapsed}")
        print(f"Finished at: {end_time}")
        
    finally:
        client.close()


if __name__ == "__main__":
    main()
