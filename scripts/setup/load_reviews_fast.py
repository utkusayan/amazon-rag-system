"""
Fast review loader - loads reviews WITHOUT vectorization.
Uses BM25 keyword search instead of semantic search.
This is MUCH faster (30-60 min vs many hours).

Reviews can still be:
- Retrieved by parent_asin (product relationship)
- Searched via BM25 keyword search
- Filtered by rating, verified_purchase, etc.
"""
import sys
import os
import json
import logging
from pathlib import Path
from tqdm import tqdm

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


def create_reviews_collection_no_vectors(client: weaviate.WeaviateClient, collection_name: str = "AmazonReviews"):
    """
    Create reviews collection WITHOUT vectorization.
    Only BM25 keyword search will be available (much faster to load).
    """
    # Delete if exists
    if client.collections.exists(collection_name):
        logger.info(f"Deleting existing collection: {collection_name}")
        client.collections.delete(collection_name)
    
    logger.info(f"Creating collection: {collection_name} (NO vectorization - BM25 only)")
    
    client.collections.create(
        name=collection_name,
        # NO vectorizer - this makes loading MUCH faster
        vectorizer_config=Configure.Vectorizer.none(),
        properties=[
            Property(name="parent_asin", data_type=DataType.TEXT, description="Parent ASIN linking to product"),
            Property(name="asin", data_type=DataType.TEXT, description="Specific product ASIN"),
            Property(name="user_id", data_type=DataType.TEXT, description="User identifier"),
            Property(name="rating", data_type=DataType.NUMBER, description="Review rating (1-5)"),
            Property(name="title", data_type=DataType.TEXT, description="Review title"),
            Property(name="text", data_type=DataType.TEXT, description="Review text content"),
            Property(name="verified_purchase", data_type=DataType.BOOL, description="Whether purchase is verified"),
            Property(name="helpful_vote", data_type=DataType.NUMBER, description="Number of helpful votes"),
            Property(name="timestamp", data_type=DataType.NUMBER, description="Review timestamp"),
        ]
    )
    
    logger.info(f"✓ Collection '{collection_name}' created (BM25 search enabled)")


def load_reviews_fast(
    client: weaviate.WeaviateClient,
    reviews_file: Path,
    collection_name: str = "AmazonReviews",
    batch_size: int = 500,  # Larger batches since no vectorization
    max_reviews: int = None,  # Limit for testing
    checkpoint_interval: int = 100000
):
    """
    Load reviews WITHOUT vectorization - much faster!
    
    Args:
        client: Weaviate client
        reviews_file: Path to reviews JSONL file
        collection_name: Collection name
        batch_size: Batch size (can be larger without vectors)
        max_reviews: Optional limit for testing
        checkpoint_interval: Save progress every N reviews
    """
    logger.info("=" * 80)
    logger.info("FAST REVIEW LOADING (NO VECTORIZATION)")
    logger.info("=" * 80)
    
    # Count total reviews
    logger.info(f"Counting reviews in {reviews_file}...")
    total_reviews = sum(1 for _ in open(reviews_file, 'r', encoding='utf-8'))
    
    if max_reviews:
        total_reviews = min(total_reviews, max_reviews)
    
    logger.info(f"Total reviews to load: {total_reviews:,}")
    
    # Checkpoint file
    checkpoint_file = Path(__file__).parent.parent.parent / 'data' / 'checkpoints' / 'fast_reviews_checkpoint.json'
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
    
    with collection.batch.fixed_size(batch_size=batch_size, concurrent_requests=4) as batch:
        with open(reviews_file, 'r', encoding='utf-8') as f:
            for i, line in enumerate(tqdm(f, total=total_reviews, desc="Loading reviews")):
                # Skip to start index
                if i < start_index:
                    continue
                
                # Check max limit
                if max_reviews and i >= max_reviews:
                    break
                
                try:
                    review = json.loads(line)
                    
                    # Prepare data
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
                    
                    # Generate UUID
                    uuid_str = f"{review_data['parent_asin']}_{review_data['user_id']}_{review_data['timestamp']}"
                    uuid = generate_uuid5(uuid_str)
                    
                    batch.add_object(properties=review_data, uuid=uuid)
                    loaded += 1
                    
                except Exception as e:
                    failed += 1
                    if failed <= 10:
                        logger.warning(f"Failed to load review at index {i}: {e}")
                
                # Checkpoint
                if (i + 1) % checkpoint_interval == 0:
                    checkpoint_data = {
                        'last_index': i + 1,
                        'loaded': loaded,
                        'failed': failed
                    }
                    with open(checkpoint_file, 'w') as cf:
                        json.dump(checkpoint_data, cf)
                    logger.info(f"Checkpoint saved at {i + 1:,} ({loaded:,} loaded, {failed} failed)")
    
    # Final stats
    logger.info("=" * 80)
    logger.info(f"✓ LOADING COMPLETE!")
    logger.info(f"  Loaded: {loaded:,}")
    logger.info(f"  Failed: {failed}")
    logger.info("=" * 80)
    
    # Remove checkpoint on success
    if failed == 0 and checkpoint_file.exists():
        checkpoint_file.unlink()
    
    return {'loaded': loaded, 'failed': failed}


def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Fast review loader (no vectorization)')
    parser.add_argument('--max', type=int, default=None, help='Maximum reviews to load (for testing)')
    parser.add_argument('--batch-size', type=int, default=500, help='Batch size')
    parser.add_argument('--recreate', action='store_true', help='Recreate collection (deletes existing data)')
    args = parser.parse_args()
    
    # Connect to Weaviate
    client = connect_to_weaviate(**WEAVIATE_CONFIG)
    
    try:
        # Check if collection exists
        if args.recreate or not client.collections.exists(REVIEWS_COLLECTION):
            create_reviews_collection_no_vectors(client, REVIEWS_COLLECTION)
        else:
            # Check current count
            reviews = client.collections.get(REVIEWS_COLLECTION)
            count = reviews.aggregate.over_all(total_count=True).total_count
            logger.info(f"Collection '{REVIEWS_COLLECTION}' exists with {count:,} reviews")
            
            if count > 0:
                response = input("Collection has data. Recreate? (y/N): ")
                if response.lower() == 'y':
                    create_reviews_collection_no_vectors(client, REVIEWS_COLLECTION)
        
        # Load reviews
        load_reviews_fast(
            client=client,
            reviews_file=SAMPLED_REVIEWS_FILE,
            collection_name=REVIEWS_COLLECTION,
            batch_size=args.batch_size,
            max_reviews=args.max
        )
        
        # Verify
        reviews = client.collections.get(REVIEWS_COLLECTION)
        final_count = reviews.aggregate.over_all(total_count=True).total_count
        logger.info(f"Final review count: {final_count:,}")
        
    finally:
        client.close()


if __name__ == "__main__":
    main()
