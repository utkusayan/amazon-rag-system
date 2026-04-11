"""
Weaviate data loading utilities for Amazon Reviews dataset.

Features:
- Exponential backoff for rate limit handling
- Checkpoint/resume capability for large loads
- Progress tracking with estimated time remaining
- Batch retry logic for transient failures
"""
import json
import time
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
import weaviate
from weaviate.util import generate_uuid5
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Default checkpoint directory
CHECKPOINT_DIR = Path(__file__).parent.parent.parent / 'data' / 'checkpoints'


class LoadingProgress:
    """Track and persist loading progress for checkpoint/resume."""
    
    def __init__(self, checkpoint_file: Optional[Path] = None):
        self.checkpoint_file = checkpoint_file
        self.loaded_count = 0
        self.failed_count = 0
        self.failed_items = []
        self.start_time = None
        self.last_checkpoint_time = None
    
    def start(self):
        """Start tracking progress."""
        self.start_time = datetime.now()
        self.last_checkpoint_time = self.start_time
    
    def update(self, success: bool = True, item_id: str = None):
        """Update progress counters."""
        if success:
            self.loaded_count += 1
        else:
            self.failed_count += 1
            if item_id:
                self.failed_items.append(item_id)
    
    def save_checkpoint(self, last_index: int):
        """Save checkpoint to file for resume capability."""
        if not self.checkpoint_file:
            return
        
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        
        checkpoint_data = {
            'last_index': last_index,
            'loaded_count': self.loaded_count,
            'failed_count': self.failed_count,
            'failed_items': self.failed_items[-100:],  # Keep last 100 failures
            'timestamp': datetime.now().isoformat()
        }
        
        with open(self.checkpoint_file, 'w') as f:
            json.dump(checkpoint_data, f, indent=2)
        
        self.last_checkpoint_time = datetime.now()
    
    @classmethod
    def load_checkpoint(cls, checkpoint_file: Path) -> Tuple[int, 'LoadingProgress']:
        """Load checkpoint and return start index and progress tracker."""
        progress = cls(checkpoint_file)
        
        if checkpoint_file.exists():
            with open(checkpoint_file) as f:
                data = json.load(f)
            
            progress.loaded_count = data.get('loaded_count', 0)
            progress.failed_count = data.get('failed_count', 0)
            progress.failed_items = data.get('failed_items', [])
            
            return data.get('last_index', 0), progress
        
        return 0, progress
    
    def get_stats(self, total: int) -> Dict:
        """Get current statistics."""
        elapsed = datetime.now() - self.start_time if self.start_time else timedelta(0)
        rate = self.loaded_count / elapsed.total_seconds() if elapsed.total_seconds() > 0 else 0
        remaining = (total - self.loaded_count) / rate if rate > 0 else 0
        
        return {
            'loaded': self.loaded_count,
            'failed': self.failed_count,
            'total': total,
            'progress_pct': (self.loaded_count / total * 100) if total > 0 else 0,
            'elapsed_seconds': elapsed.total_seconds(),
            'rate_per_second': rate,
            'eta_seconds': remaining
        }


def exponential_backoff(
    attempt: int,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    jitter: bool = True
) -> float:
    """
    Calculate delay for exponential backoff.
    
    Args:
        attempt: Current attempt number (0-indexed)
        base_delay: Base delay in seconds
        max_delay: Maximum delay cap
        jitter: Add random jitter to prevent thundering herd
    
    Returns:
        Delay in seconds
    """
    import random
    
    delay = min(base_delay * (2 ** attempt), max_delay)
    
    if jitter:
        delay = delay * (0.5 + random.random())
    
    return delay


def retry_with_backoff(
    func,
    max_retries: int = 5,
    retry_exceptions: Tuple = (Exception,),
    on_retry: callable = None
):
    """
    Retry a function with exponential backoff.
    
    Args:
        func: Function to retry (no arguments)
        max_retries: Maximum retry attempts
        retry_exceptions: Tuple of exceptions to retry on
        on_retry: Callback function(attempt, exception, delay)
    
    Returns:
        Function result
    
    Raises:
        Last exception if all retries fail
    """
    last_exception = None
    
    for attempt in range(max_retries + 1):
        try:
            return func()
        except retry_exceptions as e:
            last_exception = e
            
            if attempt == max_retries:
                break
            
            delay = exponential_backoff(attempt)
            
            if on_retry:
                on_retry(attempt, e, delay)
            
            time.sleep(delay)
    
    raise last_exception


def prepare_product_data(product: Dict) -> Dict:
    """
    Prepare product data for Weaviate insertion.
    
    Args:
        product: Raw product dictionary
    
    Returns:
        dict: Cleaned product data for Weaviate
    """
    # Concatenate features if it's a list
    features = product.get('features', [])
    if isinstance(features, list):
        features = ' '.join(str(f) for f in features if f)
    else:
        features = str(features) if features else ''
    
    # Concatenate description if it's a list
    description = product.get('description', [])
    if isinstance(description, list):
        description = ' '.join(str(d) for d in description if d)
    else:
        description = str(description) if description else ''
    
    # Convert details to JSON string
    details = product.get('details', {})
    details_str = json.dumps(details) if details else ''
    
    return {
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


def prepare_review_data(review: Dict) -> Dict:
    """
    Prepare review data for Weaviate insertion.
    
    Args:
        review: Raw review dictionary
    
    Returns:
        dict: Cleaned review data for Weaviate
    """
    # Truncate very long review text
    text = review.get('text', '')
    if len(text) > 2000:
        text = text[:2000]
    
    return {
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


def load_products_to_weaviate(
    client: weaviate.WeaviateClient,
    products: List[Dict],
    collection_name: str = "AmazonProducts",
    batch_size: int = 100,
    concurrent_requests: int = 4,
    checkpoint_interval: int = 1000,
    resume_from_checkpoint: bool = True,
    max_retries: int = 5
) -> Dict:
    """
    Load products into Weaviate collection with retry and checkpoint support.
    
    Args:
        client: Weaviate client instance
        products: List of product dictionaries
        collection_name: Name of the collection
        batch_size: Batch size for loading
        concurrent_requests: Number of concurrent requests
        checkpoint_interval: Save checkpoint every N items
        resume_from_checkpoint: Whether to resume from last checkpoint
        max_retries: Maximum retries for failed batches
    
    Returns:
        Dictionary with loading statistics
    """
    logger.info("=" * 80)
    logger.info("LOADING PRODUCTS TO WEAVIATE")
    logger.info("=" * 80)
    logger.info(f"Collection: {collection_name}")
    logger.info(f"Total products: {len(products):,}")
    logger.info(f"Batch size: {batch_size}, Concurrent requests: {concurrent_requests}")
    
    # Set up checkpoint
    checkpoint_file = CHECKPOINT_DIR / f'{collection_name}_checkpoint.json'
    start_index = 0
    
    if resume_from_checkpoint:
        start_index, progress = LoadingProgress.load_checkpoint(checkpoint_file)
        if start_index > 0:
            logger.info(f"Resuming from checkpoint at index {start_index:,}")
    else:
        progress = LoadingProgress(checkpoint_file)
    
    progress.start()
    
    collection = client.collections.get(collection_name)
    
    # Process items from start_index
    items_to_process = products[start_index:]
    
    with collection.batch.fixed_size(
        batch_size=batch_size,
        concurrent_requests=concurrent_requests
    ) as batch:
        for i, product in enumerate(tqdm(items_to_process, desc="Loading products", initial=start_index, total=len(products))):
            current_index = start_index + i
            
            try:
                # Prepare product data
                product_data = prepare_product_data(product)
                
                # Generate UUID from parent_asin
                uuid = generate_uuid5(product_data['parent_asin'])
                
                # Add to batch with retry logic
                def add_to_batch():
                    batch.add_object(
                        properties=product_data,
                        uuid=uuid
                    )
                
                retry_with_backoff(
                    add_to_batch,
                    max_retries=max_retries,
                    on_retry=lambda attempt, e, delay: logger.warning(
                        f"Retry {attempt + 1}/{max_retries} for product {product_data['parent_asin']}: {e}. Waiting {delay:.1f}s"
                    )
                )
                
                progress.update(success=True)
                
            except Exception as e:
                logger.error(f"Failed to load product {product.get('parent_asin')}: {e}")
                progress.update(success=False, item_id=product.get('parent_asin'))
            
            # Save checkpoint periodically
            if (current_index + 1) % checkpoint_interval == 0:
                progress.save_checkpoint(current_index + 1)
                stats = progress.get_stats(len(products))
                logger.info(
                    f"Checkpoint saved. Progress: {stats['progress_pct']:.1f}% "
                    f"({stats['loaded']:,}/{stats['total']:,}), "
                    f"ETA: {stats['eta_seconds']/60:.1f} min"
                )
    
    # Final checkpoint
    progress.save_checkpoint(len(products))
    
    # Clean up checkpoint file on successful completion
    if progress.failed_count == 0 and checkpoint_file.exists():
        checkpoint_file.unlink()
        logger.info("Checkpoint file removed (load complete)")
    
    stats = progress.get_stats(len(products))
    logger.info(f"✓ Products loaded successfully!")
    logger.info(f"  Loaded: {stats['loaded']:,}, Failed: {progress.failed_count}")
    logger.info(f"  Time: {stats['elapsed_seconds']/60:.1f} minutes")
    
    return stats


def load_reviews_to_weaviate(
    client: weaviate.WeaviateClient,
    reviews: List[Dict],
    collection_name: str = "AmazonReviews",
    batch_size: int = 50,
    concurrent_requests: int = 2,
    checkpoint_interval: int = 10000,
    resume_from_checkpoint: bool = True,
    max_retries: int = 5,
    rate_limit_delay: float = 0.0
) -> Dict:
    """
    Load reviews into Weaviate collection with retry and checkpoint support.
    
    Optimized for large datasets (9M+ reviews) with:
    - Smaller batch sizes to avoid rate limits
    - Checkpoint/resume for interrupted loads
    - Rate limit handling with exponential backoff
    
    Args:
        client: Weaviate client instance
        reviews: List of review dictionaries
        collection_name: Name of the collection
        batch_size: Batch size for loading (smaller for rate limit safety)
        concurrent_requests: Number of concurrent requests
        checkpoint_interval: Save checkpoint every N items
        resume_from_checkpoint: Whether to resume from last checkpoint
        max_retries: Maximum retries for failed batches
        rate_limit_delay: Optional delay between batches (seconds)
    
    Returns:
        Dictionary with loading statistics
    """
    logger.info("=" * 80)
    logger.info("LOADING REVIEWS TO WEAVIATE")
    logger.info("=" * 80)
    logger.info(f"Collection: {collection_name}")
    logger.info(f"Total reviews: {len(reviews):,}")
    logger.info(f"Batch size: {batch_size}, Concurrent requests: {concurrent_requests}")
    
    # Estimate time and cost
    estimated_tokens = len(reviews) * 100  # ~100 tokens per review avg
    estimated_cost = estimated_tokens / 1_000_000 * 0.020  # $0.020 per 1M tokens
    estimated_time_min = len(reviews) / 3000  # ~3000 reviews/min with OpenAI
    
    logger.info(f"Estimated cost: ${estimated_cost:.2f}")
    logger.info(f"Estimated time: {estimated_time_min:.0f} minutes")
    
    # Set up checkpoint
    checkpoint_file = CHECKPOINT_DIR / f'{collection_name}_checkpoint.json'
    start_index = 0
    
    if resume_from_checkpoint:
        start_index, progress = LoadingProgress.load_checkpoint(checkpoint_file)
        if start_index > 0:
            logger.info(f"Resuming from checkpoint at index {start_index:,}")
            remaining = len(reviews) - start_index
            remaining_cost = (remaining * 100) / 1_000_000 * 0.020
            logger.info(f"Remaining: {remaining:,} reviews (~${remaining_cost:.2f})")
    else:
        progress = LoadingProgress(checkpoint_file)
    
    progress.start()
    
    collection = client.collections.get(collection_name)
    
    # Process items from start_index
    items_to_process = reviews[start_index:]
    
    # Track rate limit hits for adaptive throttling
    consecutive_rate_limits = 0
    current_delay = rate_limit_delay
    
    with collection.batch.fixed_size(
        batch_size=batch_size,
        concurrent_requests=concurrent_requests
    ) as batch:
        for i, review in enumerate(tqdm(items_to_process, desc="Loading reviews", initial=start_index, total=len(reviews))):
            current_index = start_index + i
            
            try:
                # Prepare review data
                review_data = prepare_review_data(review)
                
                # Generate UUID from parent_asin + user_id + timestamp
                uuid_str = f"{review_data['parent_asin']}_{review_data['user_id']}_{review_data['timestamp']}"
                uuid = generate_uuid5(uuid_str)
                
                # Add to batch with retry logic
                def add_to_batch():
                    batch.add_object(
                        properties=review_data,
                        uuid=uuid
                    )
                
                def on_retry(attempt, e, delay):
                    nonlocal consecutive_rate_limits, current_delay
                    
                    error_str = str(e).lower()
                    if 'rate' in error_str or '429' in error_str:
                        consecutive_rate_limits += 1
                        # Increase delay after rate limit hits
                        current_delay = min(current_delay + 0.5, 5.0)
                        logger.warning(
                            f"Rate limit hit ({consecutive_rate_limits}x). "
                            f"Increasing delay to {current_delay:.1f}s. "
                            f"Waiting {delay:.1f}s before retry {attempt + 1}/{max_retries}"
                        )
                    else:
                        logger.warning(
                            f"Retry {attempt + 1}/{max_retries}: {e}. Waiting {delay:.1f}s"
                        )
                
                retry_with_backoff(
                    add_to_batch,
                    max_retries=max_retries,
                    on_retry=on_retry
                )
                
                progress.update(success=True)
                consecutive_rate_limits = 0  # Reset on success
                
                # Apply rate limit delay if set
                if current_delay > 0 and (current_index + 1) % batch_size == 0:
                    time.sleep(current_delay)
                
            except Exception as e:
                error_str = str(e).lower()
                
                # Handle rate limit exceeded (need longer wait)
                if 'rate' in error_str or '429' in error_str:
                    logger.error(f"Rate limit exceeded at index {current_index}. Saving checkpoint and waiting...")
                    progress.save_checkpoint(current_index)
                    
                    # Wait 60 seconds for rate limit reset
                    wait_time = 60
                    logger.info(f"Waiting {wait_time}s for rate limit reset...")
                    time.sleep(wait_time)
                    
                    # Retry this item
                    try:
                        review_data = prepare_review_data(review)
                        uuid_str = f"{review_data['parent_asin']}_{review_data['user_id']}_{review_data['timestamp']}"
                        uuid = generate_uuid5(uuid_str)
                        batch.add_object(properties=review_data, uuid=uuid)
                        progress.update(success=True)
                    except Exception as retry_e:
                        logger.error(f"Failed after rate limit wait: {retry_e}")
                        progress.update(success=False, item_id=uuid_str)
                else:
                    logger.error(f"Failed to load review: {e}")
                    progress.update(success=False, item_id=f"{review.get('parent_asin')}_{review.get('user_id')}")
            
            # Save checkpoint periodically
            if (current_index + 1) % checkpoint_interval == 0:
                progress.save_checkpoint(current_index + 1)
                stats = progress.get_stats(len(reviews))
                logger.info(
                    f"Checkpoint saved. Progress: {stats['progress_pct']:.1f}% "
                    f"({stats['loaded']:,}/{stats['total']:,}), "
                    f"Rate: {stats['rate_per_second']:.1f}/s, "
                    f"ETA: {stats['eta_seconds']/60:.1f} min"
                )
    
    # Final checkpoint
    progress.save_checkpoint(len(reviews))
    
    # Clean up checkpoint file on successful completion
    if progress.failed_count == 0 and checkpoint_file.exists():
        checkpoint_file.unlink()
        logger.info("Checkpoint file removed (load complete)")
    
    stats = progress.get_stats(len(reviews))
    logger.info(f"✓ Reviews loaded successfully!")
    logger.info(f"  Loaded: {stats['loaded']:,}, Failed: {progress.failed_count}")
    logger.info(f"  Time: {stats['elapsed_seconds']/60:.1f} minutes")
    logger.info(f"  Average rate: {stats['rate_per_second']:.1f} reviews/second")
    
    return stats


def clear_checkpoints(collection_name: Optional[str] = None) -> None:
    """
    Clear checkpoint files for fresh load.
    
    Args:
        collection_name: Specific collection to clear, or None for all
    """
    if not CHECKPOINT_DIR.exists():
        logger.info("No checkpoint directory found")
        return
    
    if collection_name:
        checkpoint_file = CHECKPOINT_DIR / f'{collection_name}_checkpoint.json'
        if checkpoint_file.exists():
            checkpoint_file.unlink()
            logger.info(f"Cleared checkpoint for {collection_name}")
    else:
        for f in CHECKPOINT_DIR.glob('*_checkpoint.json'):
            f.unlink()
            logger.info(f"Cleared checkpoint: {f.name}")


def get_loading_status(collection_name: str) -> Optional[Dict]:
    """
    Get current loading status from checkpoint file.
    
    Args:
        collection_name: Name of the collection
    
    Returns:
        Checkpoint data or None if no checkpoint exists
    """
    checkpoint_file = CHECKPOINT_DIR / f'{collection_name}_checkpoint.json'
    
    if checkpoint_file.exists():
        with open(checkpoint_file) as f:
            return json.load(f)
    
    return None
