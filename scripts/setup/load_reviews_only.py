"""
Load ONLY REVIEWS into Weaviate (NO vectorization - BM25 only).
Run this separately from products loading.

Usage:
    python scripts/load_reviews_only.py              # Resume from checkpoint
    python scripts/load_reviews_only.py --fresh      # Fresh start (recreate collection)
    python scripts/load_reviews_only.py --max 100000 # Load only first 100K reviews (for testing)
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
from weaviate.classes.config import Property, DataType, Configure
from weaviate.util import generate_uuid5

from config.config import (
    WEAVIATE_CONFIG,
    SAMPLED_REVIEWS_FILE,
    REVIEWS_COLLECTION
)
from src.weaviate_setup.connection import connect_to_weaviate

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

CHECKPOINT_DIR = Path(__file__).parent.parent.parent / 'data' / 'checkpoints'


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


def load_reviews(client: weaviate.WeaviateClient, reviews_file: Path, collection_name: str, 
                 batch_size: int = 1000, max_reviews: int = None):
    """Load all reviews with checkpoint support."""
    logger.info("=" * 70)
    logger.info("LOADING REVIEWS")
    logger.info("=" * 70)
    
    # Count total
    logger.info("Counting reviews...")
    with open(reviews_file, 'r', encoding='utf-8') as f:
        total = sum(1 for _ in f)
    
    if max_reviews:
        total = min(total, max_reviews)
        logger.info(f"Limited to {total:,} reviews (--max flag)")
    else:
        logger.info(f"Total reviews to load: {total:,}")
    
    # Checkpoint
    checkpoint_file = CHECKPOINT_DIR / 'reviews_checkpoint.json'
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
    skipped_duplicates = 0
    
    # Track unique UUIDs to avoid duplicates
    seen_uuids = set()
    
    with collection.batch.fixed_size(batch_size=batch_size, concurrent_requests=4) as batch:
        with open(reviews_file, 'r', encoding='utf-8') as f:
            for i, line in enumerate(tqdm(f, total=total, initial=start_index, desc="Loading reviews")):
                if i < start_index:
                    continue
                
                if max_reviews and i >= max_reviews:
                    break
                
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
                        skipped_duplicates += 1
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
                    logger.info(f"Checkpoint: {i + 1:,}/{total:,} ({loaded:,} loaded, {failed} failed, {skipped_duplicates} duplicates)")
    
    # Remove checkpoint on success
    if checkpoint_file.exists():
        checkpoint_file.unlink()
    
    logger.info(f"✓ Reviews loaded: {loaded:,}, Failed: {failed}, Duplicates skipped: {skipped_duplicates}")
    return loaded, failed


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Load reviews into Weaviate')
    parser.add_argument('--fresh', action='store_true', help='Fresh start (recreate collection)')
    parser.add_argument('--batch-size', type=int, default=1000, help='Batch size')
    parser.add_argument('--max', type=int, default=None, help='Maximum reviews to load (for testing)')
    args = parser.parse_args()
    
    start_time = datetime.now()
    
    print("=" * 70)
    print("REVIEWS LOADER")
    print("=" * 70)
    print(f"Started at: {start_time}")
    print(f"Mode: {'FRESH (recreate collection)' if args.fresh else 'RESUME (use existing collection)'}")
    if args.max:
        print(f"Limit: {args.max:,} reviews")
    print()
    
    # Connect
    client = connect_to_weaviate(**WEAVIATE_CONFIG)
    
    try:
        # Create collection if fresh or doesn't exist
        if args.fresh or not client.collections.exists(REVIEWS_COLLECTION):
            create_reviews_collection(client, REVIEWS_COLLECTION)
        else:
            # Check current count
            reviews = client.collections.get(REVIEWS_COLLECTION)
            count = reviews.aggregate.over_all(total_count=True).total_count
            logger.info(f"Collection '{REVIEWS_COLLECTION}' exists with {count:,} reviews")
        
        # Load reviews
        reviews_loaded, reviews_failed = load_reviews(
            client, SAMPLED_REVIEWS_FILE, REVIEWS_COLLECTION, 
            args.batch_size, args.max
        )
        
        # Verify
        reviews = client.collections.get(REVIEWS_COLLECTION)
        final_count = reviews.aggregate.over_all(total_count=True).total_count
        
        end_time = datetime.now()
        elapsed = end_time - start_time
        
        print("\n" + "=" * 70)
        print("REVIEWS LOADING COMPLETE!")
        print("=" * 70)
        print(f"Reviews in Weaviate: {final_count:,}")
        print(f"Total time: {elapsed}")
        print(f"Finished at: {end_time}")
        
    finally:
        client.close()


if __name__ == "__main__":
    main()
