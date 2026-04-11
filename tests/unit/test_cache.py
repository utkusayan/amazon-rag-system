"""
Unit Tests for Cache Module.

Tests caching functionality in src/utils/cache.py
for the graduation thesis requirements.

Author: Amazon RAG System Project
Date: December 2025

Run with: python scripts/test_cache.py
"""
import sys
import os
import time
import threading

# Add project root to path (tests/unit -> tests -> project_root)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from src.utils.cache import (
    SimpleCache,
    CacheEntry,
    generate_search_cache_key,
    generate_llm_cache_key,
    cached,
    get_search_cache,
    get_llm_cache,
    clear_all_caches,
    get_cache_stats,
)


# ================================================================
# Test Results Tracking
# ================================================================
class TestResults:
    """
    Test results tracker for comprehensive reporting.
    """
    
    def __init__(self):
        self.total = 0
        self.passed = 0
        self.failed = 0
        self.failures = []
    
    def add_result(self, test_name: str, passed: bool, details: str = ""):
        """Add a test result."""
        self.total += 1
        if passed:
            self.passed += 1
        else:
            self.failed += 1
            self.failures.append((test_name, details))
    
    def print_summary(self):
        """Print comprehensive test summary."""
        print("\n" + "=" * 70)
        print("TEST SUMMARY - CACHE MODULE")
        print("=" * 70)
        print(f"Total Tests: {self.total}")
        print(f"Passed: {self.passed} ({self.passed/self.total*100:.1f}%)")
        print(f"Failed: {self.failed} ({self.failed/self.total*100:.1f}%)")
        
        if self.failures:
            print("\n[X] Failed Tests:")
            for name, details in self.failures:
                print(f"  - {name}")
                if details:
                    print(f"    {details}")
        else:
            print("\n[OK] All tests passed!")
        
        print("=" * 70)
        return self.failed == 0


results = TestResults()


def print_test_header(test_name: str):
    """Print formatted test header."""
    print("\n" + "=" * 70)
    print(f"TEST: {test_name}")
    print("=" * 70)


def print_result(description: str, passed: bool, details: str = ""):
    """Print test result with status indicator."""
    status = "[PASS]" if passed else "[FAIL]"
    print(f"  {status}: {description}")
    if details:
        print(f"         {details}")


# ================================================================
# Test: CacheEntry
# ================================================================
def test_cache_entry():
    """
    Test CacheEntry class.
    
    Tests:
    - Entry creation
    - Value storage
    - TTL expiration
    - Access counting
    """
    print_test_header("CacheEntry Class")
    
    # Test 1: Entry creation
    entry = CacheEntry("test_value", ttl=2)
    passed = entry.value == "test_value"
    print_result("Entry creation with value", passed)
    results.add_result("CacheEntry: creation", passed)
    
    # Test 2: Not expired initially
    passed = not entry.is_expired()
    print_result("Entry not expired initially", passed)
    results.add_result("CacheEntry: not expired", passed)
    
    # Test 3: Access method
    value = entry.access()
    passed = value == "test_value" and entry.access_count == 1
    print_result("Entry access increments count", passed, f"access_count={entry.access_count}")
    results.add_result("CacheEntry: access", passed)
    
    # Test 4: Multiple accesses
    entry.access()
    entry.access()
    passed = entry.access_count == 3
    print_result("Multiple accesses counted", passed, f"access_count={entry.access_count}")
    results.add_result("CacheEntry: multiple access", passed)
    
    # Test 5: TTL expiration
    short_entry = CacheEntry("expires", ttl=1)
    time.sleep(1.1)
    passed = short_entry.is_expired()
    print_result("Entry expired after TTL", passed)
    results.add_result("CacheEntry: expiration", passed)
    
    # Test 6: Last accessed timestamp
    entry2 = CacheEntry("value", ttl=60)
    created_time = entry2.last_accessed
    time.sleep(0.1)
    entry2.access()
    passed = entry2.last_accessed > created_time
    print_result("Last accessed time updated", passed)
    results.add_result("CacheEntry: last_accessed", passed)


# ================================================================
# Test: SimpleCache Basic Operations
# ================================================================
def test_simple_cache_basic():
    """
    Test SimpleCache basic operations.
    
    Tests:
    - Set and get
    - Missing keys
    - Delete
    - Clear
    - Contains
    """
    print_test_header("SimpleCache Basic Operations")
    
    cache = SimpleCache(max_size=10, default_ttl=60)
    
    # Test 1: Set and Get
    cache.set("key1", "value1")
    value = cache.get("key1")
    passed = value == "value1"
    print_result("Set and Get", passed, f"value={value}")
    results.add_result("SimpleCache: set/get", passed)
    
    # Test 2: Missing key returns None
    value = cache.get("nonexistent")
    passed = value is None
    print_result("Missing key returns None", passed)
    results.add_result("SimpleCache: missing key", passed)
    
    # Test 3: Delete existing key
    cache.set("key2", "value2")
    deleted = cache.delete("key2")
    passed = deleted and cache.get("key2") is None
    print_result("Delete existing key", passed)
    results.add_result("SimpleCache: delete", passed)
    
    # Test 4: Delete non-existing key
    deleted = cache.delete("nonexistent")
    passed = not deleted
    print_result("Delete non-existing returns False", passed)
    results.add_result("SimpleCache: delete missing", passed)
    
    # Test 5: Clear cache
    cache.set("a", 1)
    cache.set("b", 2)
    cache.set("c", 3)
    count = cache.clear()
    passed = count >= 3 and len(cache) == 0
    print_result("Clear cache", passed, f"cleared {count} entries")
    results.add_result("SimpleCache: clear", passed)
    
    # Test 6: __contains__ (in operator)
    cache.set("exists", "yes")
    passed = "exists" in cache and "missing" not in cache
    print_result("Contains operator (__contains__)", passed)
    results.add_result("SimpleCache: contains", passed)
    
    # Test 7: __len__
    cache.clear()
    cache.set("a", 1)
    cache.set("b", 2)
    passed = len(cache) == 2
    print_result("Length operator (__len__)", passed, f"len={len(cache)}")
    results.add_result("SimpleCache: len", passed)


# ================================================================
# Test: SimpleCache TTL
# ================================================================
def test_cache_ttl():
    """
    Test cache TTL (Time To Live) functionality.
    
    Tests:
    - Default TTL
    - Custom TTL per entry
    - Expired entries return None
    """
    print_test_header("SimpleCache TTL (Time To Live)")
    
    cache = SimpleCache(max_size=10, default_ttl=1)
    
    # Test 1: Entry exists before TTL
    cache.set("expires", "soon")
    passed = cache.get("expires") == "soon"
    print_result("Entry exists before TTL", passed)
    results.add_result("Cache TTL: before expiry", passed)
    
    # Test 2: Entry gone after TTL
    time.sleep(1.1)
    passed = cache.get("expires") is None
    print_result("Entry expired after TTL", passed)
    results.add_result("Cache TTL: after expiry", passed)
    
    # Test 3: Custom TTL per entry
    cache2 = SimpleCache(max_size=10, default_ttl=60)
    cache2.set("short_lived", "value", ttl=1)
    cache2.set("long_lived", "value", ttl=60)
    
    time.sleep(1.1)
    
    short_expired = cache2.get("short_lived") is None
    long_exists = cache2.get("long_lived") == "value"
    passed = short_expired and long_exists
    print_result("Custom TTL per entry", passed, 
                 f"short_expired={short_expired}, long_exists={long_exists}")
    results.add_result("Cache TTL: custom ttl", passed)
    
    # Test 4: cleanup_expired
    cache3 = SimpleCache(max_size=10, default_ttl=1)
    cache3.set("a", 1)
    cache3.set("b", 2)
    cache3.set("c", 3)
    time.sleep(1.1)
    removed = cache3.cleanup_expired()
    passed = removed == 3 and len(cache3) == 0
    print_result("cleanup_expired removes expired", passed, f"removed={removed}")
    results.add_result("Cache TTL: cleanup_expired", passed)


# ================================================================
# Test: SimpleCache Eviction (LRU)
# ================================================================
def test_cache_eviction():
    """
    Test cache eviction when max size is reached.
    
    Tests:
    - Eviction when full
    - LRU (Least Recently Used) eviction strategy
    """
    print_test_header("SimpleCache Eviction (LRU)")
    
    # Small cache to test eviction
    cache = SimpleCache(max_size=3, default_ttl=60)
    
    # Fill cache (sleep between ops so timestamps differ on Windows)
    cache.set("a", 1)
    time.sleep(0.02)
    cache.set("b", 2)
    time.sleep(0.02)
    cache.set("c", 3)
    time.sleep(0.02)
    
    # Access 'a' to make it recently used
    cache.get("a")
    time.sleep(0.02)
    
    # Add new entry - should evict 'b' (least recently accessed)
    cache.set("d", 4)
    
    # Test 1: 'b' should be evicted
    passed = cache.get("b") is None
    print_result("Least recently used evicted (b)", passed)
    results.add_result("Cache eviction: LRU evicted", passed)
    
    # Test 2: 'a' should still exist (was accessed)
    passed = cache.get("a") == 1
    print_result("Recently accessed kept (a)", passed)
    results.add_result("Cache eviction: recent kept", passed)
    
    # Test 3: New entry exists
    passed = cache.get("d") == 4
    print_result("New entry added (d)", passed)
    results.add_result("Cache eviction: new entry", passed)
    
    # Test 4: Eviction counter in stats
    stats = cache.stats()
    passed = stats['evictions'] >= 1
    print_result("Eviction counter tracked", passed, f"evictions={stats['evictions']}")
    results.add_result("Cache eviction: counter", passed)


# ================================================================
# Test: Cache Statistics
# ================================================================
def test_cache_stats():
    """
    Test cache statistics tracking.
    
    Tests:
    - Hit/miss counting
    - Hit rate calculation
    - Stats dictionary structure
    """
    print_test_header("Cache Statistics")
    
    cache = SimpleCache(max_size=10, default_ttl=60)
    
    # Setup: add entry and make some accesses
    cache.set("key", "value")
    cache.get("key")      # Hit
    cache.get("key")      # Hit
    cache.get("missing")  # Miss
    cache.get("missing")  # Miss
    cache.get("key")      # Hit
    
    stats = cache.stats()
    
    # Test 1: Hits counted correctly
    passed = stats['hits'] == 3
    print_result("Hits counted correctly", passed, f"hits={stats['hits']}")
    results.add_result("Cache stats: hits", passed)
    
    # Test 2: Misses counted correctly
    passed = stats['misses'] == 2
    print_result("Misses counted correctly", passed, f"misses={stats['misses']}")
    results.add_result("Cache stats: misses", passed)
    
    # Test 3: Hit rate calculated
    passed = 'hit_rate' in stats and '60' in stats['hit_rate']  # 3/5 = 60%
    print_result("Hit rate calculated", passed, f"hit_rate={stats['hit_rate']}")
    results.add_result("Cache stats: hit_rate", passed)
    
    # Test 4: Size tracked
    passed = stats['size'] == 1 and stats['max_size'] == 10
    print_result("Size tracked", passed, f"size={stats['size']}/{stats['max_size']}")
    results.add_result("Cache stats: size", passed)
    
    # Test 5: Default TTL in stats
    passed = stats['default_ttl'] == 60
    print_result("Default TTL in stats", passed, f"default_ttl={stats['default_ttl']}")
    results.add_result("Cache stats: default_ttl", passed)


# ================================================================
# Test: Cache Key Generators
# ================================================================
def test_cache_key_generators():
    """
    Test cache key generation functions.
    
    Tests:
    - Consistent key generation
    - Case normalization
    - Parameter inclusion in key
    """
    print_test_header("Cache Key Generators")
    
    # Test 1: Search key consistency
    key1 = generate_search_cache_key("running shoes", "rrf", min_price=20, max_price=100)
    key2 = generate_search_cache_key("running shoes", "rrf", min_price=20, max_price=100)
    passed = key1 == key2
    print_result("Same params = same search key", passed)
    results.add_result("Key gen: search consistency", passed)
    
    # Test 2: Case normalization
    key3 = generate_search_cache_key("Running Shoes", "rrf", min_price=20, max_price=100)
    passed = key1 == key3
    print_result("Case normalized in search key", passed)
    results.add_result("Key gen: case normalization", passed)
    
    # Test 3: Different params = different key
    key4 = generate_search_cache_key("running shoes", "rrf", min_price=30)  # Different min_price
    passed = key1 != key4
    print_result("Different params = different key", passed)
    results.add_result("Key gen: different params", passed)
    
    # Test 4: LLM key consistency
    llm_key1 = generate_llm_cache_key("Find shoes", "You are helpful", "gpt-4")
    llm_key2 = generate_llm_cache_key("Find shoes", "You are helpful", "gpt-4")
    passed = llm_key1 == llm_key2
    print_result("LLM key consistency", passed)
    results.add_result("Key gen: LLM consistency", passed)
    
    # Test 5: Different model = different key
    llm_key3 = generate_llm_cache_key("Find shoes", "You are helpful", "gpt-3.5-turbo")
    passed = llm_key1 != llm_key3
    print_result("Different model = different key", passed)
    results.add_result("Key gen: different model", passed)
    
    # Test 6: Key is a hash (32 char hex)
    passed = len(key1) == 32 and all(c in '0123456789abcdef' for c in key1)
    print_result("Key is MD5 hash format", passed, f"key={key1}")
    results.add_result("Key gen: hash format", passed)


# ================================================================
# Test: @cached Decorator
# ================================================================
def test_cached_decorator():
    """
    Test @cached decorator for function caching.
    
    Tests:
    - First call executes function
    - Second call uses cache
    - Different args = different cache entries
    """
    print_test_header("@cached Decorator")
    
    cache = SimpleCache(max_size=10, default_ttl=60)
    call_count = 0
    
    @cached(cache, key_func=lambda x: f"compute:{x}")
    def expensive_computation(x):
        nonlocal call_count
        call_count += 1
        return x * 2
    
    # Test 1: First call executes function
    result1 = expensive_computation(5)
    passed = result1 == 10 and call_count == 1
    print_result("First call executes function", passed, f"result={result1}, calls={call_count}")
    results.add_result("Decorator: first call", passed)
    
    # Test 2: Second call uses cache
    result2 = expensive_computation(5)
    passed = result2 == 10 and call_count == 1  # Still 1!
    print_result("Second call uses cache", passed, f"result={result2}, calls={call_count}")
    results.add_result("Decorator: cache hit", passed)
    
    # Test 3: Different arg executes function
    result3 = expensive_computation(10)
    passed = result3 == 20 and call_count == 2
    print_result("Different arg executes function", passed, f"result={result3}, calls={call_count}")
    results.add_result("Decorator: different arg", passed)
    
    # Test 4: Return to first arg still cached
    result4 = expensive_computation(5)
    passed = result4 == 10 and call_count == 2  # Still 2!
    print_result("Return to first arg uses cache", passed, f"calls={call_count}")
    results.add_result("Decorator: cached still", passed)


# ================================================================
# Test: Thread Safety
# ================================================================
def test_thread_safety():
    """
    Test cache thread safety.
    
    Tests:
    - Concurrent writes don't corrupt data
    - Concurrent reads are safe
    """
    print_test_header("Thread Safety")
    
    cache = SimpleCache(max_size=100, default_ttl=60)
    errors = []
    
    def writer(thread_id):
        try:
            for i in range(50):
                cache.set(f"key_{thread_id}_{i}", f"value_{thread_id}_{i}")
        except Exception as e:
            errors.append(f"Writer {thread_id}: {e}")
    
    def reader(thread_id):
        try:
            for i in range(50):
                cache.get(f"key_{thread_id}_{i}")
        except Exception as e:
            errors.append(f"Reader {thread_id}: {e}")
    
    # Start multiple threads
    threads = []
    for i in range(5):
        t1 = threading.Thread(target=writer, args=(i,))
        t2 = threading.Thread(target=reader, args=(i,))
        threads.extend([t1, t2])
    
    for t in threads:
        t.start()
    
    for t in threads:
        t.join()
    
    passed = len(errors) == 0
    print_result("Concurrent access without errors", passed, 
                 f"errors={errors}" if errors else "no errors")
    results.add_result("Thread safety: no errors", passed)
    
    # Verify some data integrity (check most-recent entries that are unlikely evicted)
    passed = cache.get("key_0_49") is not None or cache.get("key_4_49") is not None
    print_result("Data integrity maintained", passed)
    results.add_result("Thread safety: data integrity", passed)


# ================================================================
# Test: Global Caches
# ================================================================
def test_global_caches():
    """
    Test global cache instances and functions.
    
    Tests:
    - Global cache creation
    - Singleton pattern
    - Clear all caches
    - Get stats for all
    """
    print_test_header("Global Caches")
    
    # Clear first to ensure clean state
    clear_all_caches()
    
    # Test 1: Global caches created
    search_cache = get_search_cache()
    llm_cache = get_llm_cache()
    passed = search_cache is not None and llm_cache is not None
    print_result("Global caches created", passed)
    results.add_result("Global caches: creation", passed)
    
    # Test 2: Singleton pattern (same instance returned)
    search_cache2 = get_search_cache()
    llm_cache2 = get_llm_cache()
    passed = search_cache is search_cache2 and llm_cache is llm_cache2
    print_result("Singleton pattern (same instance)", passed)
    results.add_result("Global caches: singleton", passed)
    
    # Test 3: Add data and verify
    search_cache.set("test_key", "test_value")
    llm_cache.set("llm_key", "llm_value")
    passed = search_cache.get("test_key") == "test_value"
    print_result("Data can be stored", passed)
    results.add_result("Global caches: store data", passed)
    
    # Test 4: Get stats for all
    stats = get_cache_stats()
    passed = 'search' in stats and 'llm' in stats
    print_result("Get stats for all caches", passed, f"keys={list(stats.keys())}")
    results.add_result("Global caches: get_stats", passed)
    
    # Test 5: Clear all caches
    cleared = clear_all_caches()
    passed = len(search_cache) == 0 and len(llm_cache) == 0
    print_result("Clear all caches", passed, f"cleared={cleared}")
    results.add_result("Global caches: clear_all", passed)


# ================================================================
# Main Test Runner
# ================================================================
def main():
    """Run all cache tests and generate report."""
    print("\n" + "=" * 70)
    print("CACHE MODULE TESTS")
    print("src/utils/cache.py")
    print("For Graduation Thesis - December 2025")
    print("=" * 70)
    
    # Run all tests
    test_cache_entry()
    test_simple_cache_basic()
    test_cache_ttl()
    test_cache_eviction()
    test_cache_stats()
    test_cache_key_generators()
    test_cached_decorator()
    test_thread_safety()
    test_global_caches()
    
    # Print summary
    all_passed = results.print_summary()
    
    return 0 if all_passed else 1


if __name__ == '__main__':
    exit(main())
