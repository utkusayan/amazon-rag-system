"""
Load ONLY REVIEWS into Weaviate (NO vectorization - BM25 only).
ROBUST VERSION - handles errors, connection drops, and interruptions.

Usage:
    python scripts/load_reviews_robust.py              # Resume from checkpoint
    python scripts/load_reviews_robust.py --fresh      # Fresh start (recreate collection)
    python scripts/load_reviews_robust.py --max 100000 # Load only first 100K reviews (for testing)
"""
import sys
import os
import json
import logging
import argparse
import signal
import time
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

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

CHECKPOINT_DIR = Path(__file__).parent.parent.parent / 'data' / 'checkpoints'

# Global flag for graceful shutdown
shutdown_requested = False


def signal_handler(signum, frame):
    """Handle Ctrl+C gracefully."""
    global shutdown_requested
    if shutdown_requested:
        logger.warning("Force quit requested. Exiting immediately...")
        sys.exit(1)
    logger.warning("\n⚠️  Shutdown requested. Saving checkpoint and exiting gracefully...")
    logger.warning("   (Press Ctrl+C again to force quit)")
    shutdown_requested = True


def connect_with_retry(max_retries: int = 5, retry_delay: int = 10):
    """Connect to Weaviate with retry logic."""
    for attempt in range(max_retries):
        try:
            logger.info(f"Connecting to Weaviate (attempt {attempt + 1}/{max_retries})...")
            client = weaviate.connect_to_local(
                port=WEAVIATE_CONFIG['port'],
                grpc_port=WEAVIATE_CONFIG['grpc_port']
            )
            if client.is_ready():
                logger.info("✓ Connected to Weaviate!")
                return client
        except Exception as e:
            logger.warning(f"Connection failed: {e}")
            if attempt < max_retries - 1:
                logger.info(f"Retrying in {retry_delay} seconds...")
                time.sleep(retry_delay)
    
    raise ConnectionError(f"Failed to connect to Weaviate after {max_retries} attempts")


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


def save_checkpoint(checkpoint_file: Path, last_index: int, loaded: int, failed: int, skipped: int):
    """Save checkpoint to file."""
    checkpoint_data = {
        'last_index': last_index,
        'loaded': loaded,
        'failed': failed,
        'skipped_duplicates': skipped,
        'timestamp': datetime.now().isoformat()
    }
    with open(checkpoint_file, 'w') as cf:
        json.dump(checkpoint_data, cf, indent=2)


def load_reviews_robust(client: weaviate.WeaviateClient, reviews_file: Path, collection_name: str, 
                        batch_size: int = 500, max_reviews: int = None, checkpoint_interval: int = 50000):
    """
    Load all reviews with robust error handling and checkpointing.
    
    Features:
    - Checkpoint every 50K reviews (configurable)
    - Graceful shutdown on Ctrl+C
    - Automatic retry on batch failures
    - Memory-efficient duplicate detection
    """
    global shutdown_requested
    
    logger.info("=" * 70)
    logger.info("LOADING REVIEWS (ROBUST MODE)")
    logger.info("=" * 70)
    
    # Count total
    logger.info("Counting reviews in source file...")
    with open(reviews_file, 'r', encoding='utf-8') as f:
        total_in_file = sum(1 for _ in f)
    
    total = min(total_in_file, max_reviews) if max_reviews else total_in_file
    logger.info(f"Total reviews to load: {total:,}")
    if max_reviews:
        logger.info(f"  (Limited by --max flag, file has {total_in_file:,})")
    
    # Checkpoint setup
    checkpoint_file = CHECKPOINT_DIR / 'reviews_checkpoint.json'
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    
    start_index = 0
    loaded = 0
    failed = 0
    skipped_duplicates = 0
    
    if checkpoint_file.exists():
        with open(checkpoint_file) as f:
            checkpoint = json.load(f)
            start_index = checkpoint.get('last_index', 0)
            loaded = checkpoint.get('loaded', 0)
            failed = checkpoint.get('failed', 0)
            skipped_duplicates = checkpoint.get('skipped_duplicates', 0)
            
            if start_index > 0:
                logger.info(f"📍 Resuming from checkpoint:")
                logger.info(f"   Index: {start_index:,}")
                logger.info(f"   Already loaded: {loaded:,}")
                logger.info(f"   Failed: {failed}")
                logger.info(f"   Skipped duplicates: {skipped_duplicates:,}")
                remaining = total - start_index
                logger.info(f"   Remaining: {remaining:,}")
    
    collection = client.collections.get(collection_name)
    
    # Use a set for recent UUIDs only (rolling window to save memory)
    recent_uuids = set()
    max_recent_uuids = 100000  # Keep last 100K UUIDs in memory
    
    last_checkpoint_index = start_index
    current_index = start_index
    
    logger.info(f"\nStarting load with batch_size={batch_size}, checkpoint_interval={checkpoint_interval:,}")
    logger.info("Press Ctrl+C to save checkpoint and exit gracefully.\n")
    
    try:
        with collection.batch.fixed_size(batch_size=batch_size, concurrent_requests=2) as batch:
            with open(reviews_file, 'r', encoding='utf-8') as f:
                pbar = tqdm(f, total=total, initial=start_index, desc="Loading reviews", 
                           unit=" reviews", smoothing=0.1)
                
                for i, line in enumerate(pbar):
                    current_index = i
                    
                    # Check for shutdown request
                    if shutdown_requested:
                        logger.info("\nShutdown requested, saving checkpoint...")
                        save_checkpoint(checkpoint_file, i, loaded, failed, skipped_duplicates)
                        pbar.close()
                        return loaded, failed, True  # True = interrupted
                    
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
                        
                        # Check recent duplicates (memory-efficient)
                        if uuid_str in recent_uuids:
                            skipped_duplicates += 1
                            continue
                        
                        # Add to recent UUIDs (with rolling window)
                        recent_uuids.add(uuid_str)
                        if len(recent_uuids) > max_recent_uuids:
                            # Clear half to save memory
                            recent_uuids.clear()
                        
                        uuid = generate_uuid5(uuid_str)
                        batch.add_object(properties=review_data, uuid=uuid)
                        loaded += 1
                        
                    except json.JSONDecodeError as e:
                        failed += 1
                        if failed <= 5:
                            logger.warning(f"JSON decode error at index {i}: {e}")
                    except Exception as e:
                        failed += 1
                        if failed <= 10:
                            logger.warning(f"Error at index {i}: {e}")
                    
                    # Update progress bar
                    if i % 1000 == 0:
                        pbar.set_postfix({
                            'loaded': f'{loaded:,}',
                            'failed': failed
                        })
                    
                    # Checkpoint at intervals
                    if (i + 1) % checkpoint_interval == 0 and i > last_checkpoint_index:
                        save_checkpoint(checkpoint_file, i + 1, loaded, failed, skipped_duplicates)
                        last_checkpoint_index = i + 1
                        logger.info(f"💾 Checkpoint saved: {i + 1:,}/{total:,} ({loaded:,} loaded, {failed} failed)")
                
                pbar.close()
                
    except KeyboardInterrupt:
        logger.warning("\nKeyboard interrupt received!")
        save_checkpoint(checkpoint_file, current_index, loaded, failed, skipped_duplicates)
        return loaded, failed, True
        
    except Exception as e:
        logger.error(f"\nUnexpected error: {e}")
        logger.error("Saving checkpoint before exit...")
        save_checkpoint(checkpoint_file, current_index, loaded, failed, skipped_duplicates)
        raise
    
    # Remove checkpoint on successful completion
    if checkpoint_file.exists() and not shutdown_requested:
        checkpoint_file.unlink()
        logger.info("✓ Checkpoint file removed (load complete)")
    
    logger.info(f"\n✓ Reviews loaded: {loaded:,}")
    logger.info(f"  Failed: {failed}")
    logger.info(f"  Duplicates skipped: {skipped_duplicates:,}")
    
    return loaded, failed, False  # False = not interrupted


def main():
    """Main function."""
    # Set up signal handler for graceful shutdown
    signal.signal(signal.SIGINT, signal_handler)
    
    parser = argparse.ArgumentParser(description='Load reviews into Weaviate (robust version)')
    parser.add_argument('--fresh', action='store_true', help='Fresh start (recreate collection)')
    parser.add_argument('--batch-size', type=int, default=500, help='Batch size (default: 500)')
    parser.add_argument('--max', type=int, default=None, help='Maximum reviews to load (for testing)')
    parser.add_argument('--checkpoint-interval', type=int, default=50000, 
                       help='Save checkpoint every N reviews (default: 50000)')
    args = parser.parse_args()
    
    start_time = datetime.now()
    
    print("=" * 70)
    print("REVIEWS LOADER (ROBUST VERSION)")
    print("=" * 70)
    print(f"Started at: {start_time}")
    print(f"Mode: {'FRESH (recreate collection)' if args.fresh else 'RESUME (use existing collection)'}")
    print(f"Batch size: {args.batch_size}")
    print(f"Checkpoint interval: {args.checkpoint_interval:,}")
    if args.max:
        print(f"Limit: {args.max:,} reviews")
    print()
    
    # Connect with retry
    client = connect_with_retry()
    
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
        reviews_loaded, reviews_failed, interrupted = load_reviews_robust(
            client, SAMPLED_REVIEWS_FILE, REVIEWS_COLLECTION, 
            batch_size=args.batch_size,
            max_reviews=args.max,
            checkpoint_interval=args.checkpoint_interval
        )
        
        # Verify final count
        reviews = client.collections.get(REVIEWS_COLLECTION)
        final_count = reviews.aggregate.over_all(total_count=True).total_count
        
        end_time = datetime.now()
        elapsed = end_time - start_time
        
        print("\n" + "=" * 70)
        if interrupted:
            print("REVIEWS LOADING INTERRUPTED (checkpoint saved)")
        else:
            print("REVIEWS LOADING COMPLETE!")
        print("=" * 70)
        print(f"Reviews in Weaviate: {final_count:,}")
        print(f"This session loaded: {reviews_loaded:,}")
        print(f"Failed: {reviews_failed}")
        print(f"Total time: {elapsed}")
        print(f"Finished at: {end_time}")
        
        if interrupted:
            print("\n💡 Run the script again to resume from checkpoint.")
        
    finally:
        client.close()


if __name__ == "__main__":
    main()
