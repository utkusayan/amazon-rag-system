"""
Caching Module for RAG System.
Provides in-memory caching with TTL support for search results and LLM responses.
"""
import time
import hashlib
import threading
from typing import Any, Optional, Dict, Callable
from functools import wraps
import logging

# Module logger
logger = logging.getLogger(__name__)


# ================================================================
# Cache Entry Class
# ================================================================

class CacheEntry:
    """
    Represents a single cache entry with metadata.
    """
    
    def __init__(self, value: Any, ttl: int = 300):
        """
        Create cache entry.
        
        Args:
            value: Cached value
            ttl: Time to live in seconds
        """
        self.value = value
        self.created_at = time.time()
        self.ttl = ttl
        self.access_count = 0
        self.last_accessed = self.created_at
    
    def is_expired(self) -> bool:
        """Check if entry has expired."""
        return time.time() - self.created_at > self.ttl
    
    def access(self) -> Any:
        """Access the cached value and update metadata."""
        self.access_count += 1
        self.last_accessed = time.time()
        return self.value


# ================================================================
# Simple In-Memory Cache
# ================================================================

class SimpleCache:
    """
    Thread-safe in-memory cache with TTL support.
    
    Features:
    - TTL (time-to-live) for automatic expiration
    - LRU-like eviction when max size is reached
    - Thread-safe operations
    - Statistics tracking
    
    Example:
        cache = SimpleCache(max_size=100, default_ttl=300)
        cache.set('key', 'value')
        value = cache.get('key')
    """
    
    def __init__(
        self,
        max_size: int = 100,
        default_ttl: int = 300,
        cleanup_interval: int = 60
    ):
        """
        Initialize cache.
        
        Args:
            max_size: Maximum number of entries
            default_ttl: Default TTL in seconds
            cleanup_interval: Interval for automatic cleanup
        """
        self._cache: Dict[str, CacheEntry] = {}
        self._lock = threading.RLock()
        self._max_size = max_size
        self._default_ttl = default_ttl
        
        # Statistics
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        
        # Background cleanup (optional)
        self._cleanup_interval = cleanup_interval
        self._cleanup_thread = None
    
    def get(self, key: str) -> Optional[Any]:
        """
        Get value from cache.
        
        Args:
            key: Cache key
            
        Returns:
            Cached value or None if not found/expired
        """
        with self._lock:
            entry = self._cache.get(key)
            
            if entry is None:
                self._misses += 1
                return None
            
            if entry.is_expired():
                del self._cache[key]
                self._misses += 1
                return None
            
            self._hits += 1
            return entry.access()
    
    def set(
        self,
        key: str,
        value: Any,
        ttl: int = None
    ) -> None:
        """
        Set value in cache.
        
        Args:
            key: Cache key
            value: Value to cache
            ttl: Optional TTL override
        """
        with self._lock:
            # Evict if at capacity
            if len(self._cache) >= self._max_size and key not in self._cache:
                self._evict_one()
            
            self._cache[key] = CacheEntry(
                value=value,
                ttl=ttl or self._default_ttl
            )
    
    def delete(self, key: str) -> bool:
        """
        Delete entry from cache.
        
        Args:
            key: Cache key
            
        Returns:
            True if entry was deleted
        """
        with self._lock:
            if key in self._cache:
                del self._cache[key]
                return True
            return False
    
    def clear(self) -> int:
        """
        Clear all entries.
        
        Returns:
            Number of entries cleared
        """
        with self._lock:
            count = len(self._cache)
            self._cache.clear()
            return count
    
    def cleanup_expired(self) -> int:
        """
        Remove expired entries.
        
        Returns:
            Number of entries removed
        """
        with self._lock:
            expired_keys = [
                key for key, entry in self._cache.items()
                if entry.is_expired()
            ]
            for key in expired_keys:
                del self._cache[key]
            return len(expired_keys)
    
    def _evict_one(self) -> None:
        """Evict one entry (LRU-like: oldest last accessed)."""
        if not self._cache:
            return
        
        # Find least recently accessed
        oldest_key = min(
            self._cache.keys(),
            key=lambda k: self._cache[k].last_accessed
        )
        del self._cache[oldest_key]
        self._evictions += 1
    
    def stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.
        
        Returns:
            Dictionary with cache stats
        """
        with self._lock:
            total = self._hits + self._misses
            hit_rate = (self._hits / total * 100) if total > 0 else 0
            
            return {
                'size': len(self._cache),
                'max_size': self._max_size,
                'hits': self._hits,
                'misses': self._misses,
                'hit_rate': f'{hit_rate:.1f}%',
                'evictions': self._evictions,
                'default_ttl': self._default_ttl
            }
    
    def __len__(self) -> int:
        return len(self._cache)
    
    def __contains__(self, key: str) -> bool:
        with self._lock:
            entry = self._cache.get(key)
            if entry is None or entry.is_expired():
                return False
            return True


# ================================================================
# Cache Key Generators
# ================================================================

def generate_search_cache_key(
    query: str,
    search_type: str = 'general',
    **kwargs
) -> str:
    """
    Generate cache key for search queries.
    
    Args:
        query: Search query
        search_type: Type of search (bm25, vector, rrf)
        **kwargs: Additional parameters to include in key
        
    Returns:
        Cache key string
    """
    # Normalize query
    query_normalized = query.lower().strip()
    
    # Build key components
    key_parts = [f"search:{search_type}", query_normalized]
    
    # Add sorted kwargs
    for k, v in sorted(kwargs.items()):
        if v is not None:
            key_parts.append(f"{k}={v}")
    
    # Hash for consistent key length
    key_string = "|".join(key_parts)
    return hashlib.md5(key_string.encode()).hexdigest()


def generate_llm_cache_key(
    prompt: str,
    system_prompt: str = '',
    model: str = ''
) -> str:
    """
    Generate cache key for LLM requests.
    
    Args:
        prompt: User prompt
        system_prompt: System prompt
        model: Model name
        
    Returns:
        Cache key string
    """
    key_string = f"llm:{model}|{system_prompt[:100]}|{prompt}"
    return hashlib.md5(key_string.encode()).hexdigest()


# ================================================================
# Caching Decorator
# ================================================================

def cached(
    cache: SimpleCache,
    key_func: Callable[..., str] = None,
    ttl: int = None
):
    """
    Decorator for caching function results.
    
    Args:
        cache: Cache instance to use
        key_func: Function to generate cache key from args
        ttl: Optional TTL override
        
    Returns:
        Decorated function
        
    Example:
        @cached(my_cache, key_func=lambda x: f"result:{x}")
        def expensive_function(x):
            return compute_something(x)
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Generate cache key
            if key_func:
                key = key_func(*args, **kwargs)
            else:
                # Default key from function name and args
                key_parts = [func.__name__] + [str(a) for a in args]
                key_parts.extend(f"{k}={v}" for k, v in sorted(kwargs.items()))
                key = hashlib.md5("|".join(key_parts).encode()).hexdigest()
            
            # Try to get from cache
            cached_result = cache.get(key)
            if cached_result is not None:
                logger.debug(f"Cache hit for {func.__name__}")
                return cached_result
            
            # Execute function
            result = func(*args, **kwargs)
            
            # Store in cache
            cache.set(key, result, ttl)
            logger.debug(f"Cached result for {func.__name__}")
            
            return result
        
        return wrapper
    return decorator


# ================================================================
# Global Cache Instances
# ================================================================

# Search results cache (larger, shorter TTL)
_search_cache: Optional[SimpleCache] = None

# LLM response cache (smaller, longer TTL)
_llm_cache: Optional[SimpleCache] = None


def get_search_cache() -> SimpleCache:
    """Get or create the global search cache."""
    global _search_cache
    if _search_cache is None:
        from config.config import CACHE_CONFIG
        _search_cache = SimpleCache(
            max_size=CACHE_CONFIG.get('search_cache_size', 100),
            default_ttl=CACHE_CONFIG.get('search_cache_ttl', 300)
        )
        logger.info("Search cache initialized")
    return _search_cache


def get_llm_cache() -> SimpleCache:
    """Get or create the global LLM cache."""
    global _llm_cache
    if _llm_cache is None:
        from config.config import CACHE_CONFIG
        _llm_cache = SimpleCache(
            max_size=CACHE_CONFIG.get('llm_cache_size', 50),
            default_ttl=CACHE_CONFIG.get('llm_cache_ttl', 600)
        )
        logger.info("LLM cache initialized")
    return _llm_cache


def clear_all_caches() -> Dict[str, int]:
    """
    Clear all global caches.
    
    Returns:
        Dictionary with number of entries cleared per cache
    """
    cleared = {}
    
    global _search_cache, _llm_cache
    
    if _search_cache:
        cleared['search'] = _search_cache.clear()
    
    if _llm_cache:
        cleared['llm'] = _llm_cache.clear()
    
    logger.info(f"Cleared caches: {cleared}")
    return cleared


def get_cache_stats() -> Dict[str, Dict[str, Any]]:
    """
    Get statistics for all caches.
    
    Returns:
        Dictionary with stats per cache
    """
    stats = {}
    
    if _search_cache:
        stats['search'] = _search_cache.stats()
    
    if _llm_cache:
        stats['llm'] = _llm_cache.stats()
    
    return stats
