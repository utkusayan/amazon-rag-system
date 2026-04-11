"""
Test script for Review Semantic Search implementation.
Tests vector search, BM25, RRF, aspect-based search, and smart context selection.
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import weaviate
from src.rag.review_retriever import (
    vector_search_reviews,
    bm25_search_reviews,
    rrf_search_reviews,
    search_reviews_by_aspect,
    get_aspect_summary,
    compare_products_by_reviews,
    get_smart_reviews_for_context,
    get_top_reviews,
    ASPECT_KEYWORDS
)
from src.rag.product_search import rrf_search_products
from config.config import WEAVIATE_CONFIG


def print_review(review: dict, index: int = None):
    """Print a single review in formatted way."""
    prefix = f"{index}. " if index else ""
    rating = review.get('rating', 'N/A')
    text = review.get('text', '')[:200]
    if len(review.get('text', '')) > 200:
        text += '...'
    helpful = review.get('helpful_vote', 0)
    
    print(f"{prefix}★ {rating}/5 | Helpful: {helpful}")
    print(f"   {text}")
    print()


def print_section(title: str):
    """Print section header."""
    print(f"\n{'='*80}")
    print(f" {title}")
    print(f"{'='*80}\n")


def test_vector_search(client):
    """Test vector semantic search on reviews."""
    print_section("TEST 1: Vector Semantic Search")
    
    queries = [
        "comfortable for walking all day",
        "runs small need to size up",
        "great quality material feels premium",
        "perfect for summer weather"
    ]
    
    for query in queries:
        print(f"Query: '{query}'")
        print("-" * 40)
        
        results = vector_search_reviews(client, query, limit=3)
        
        if results:
            for i, review in enumerate(results, 1):
                print_review(review, i)
        else:
            print("No results found.\n")


def test_bm25_search(client):
    """Test BM25 keyword search on reviews."""
    print_section("TEST 2: BM25 Keyword Search")
    
    queries = [
        "waterproof",
        "true to size",
        "fell apart",
        "recommend"
    ]
    
    for query in queries:
        print(f"Query: '{query}'")
        print("-" * 40)
        
        results = bm25_search_reviews(client, query, limit=3)
        
        if results:
            for i, review in enumerate(results, 1):
                print_review(review, i)
        else:
            print("No results found.\n")


def test_rrf_search(client):
    """Test RRF hybrid search on reviews."""
    print_section("TEST 3: RRF Hybrid Search")
    
    query = "comfortable shoes for standing all day"
    print(f"Query: '{query}'")
    print("-" * 40)
    
    # Compare all three methods
    print("\n📊 BM25 Results:")
    bm25_results = bm25_search_reviews(client, query, limit=5)
    for i, review in enumerate(bm25_results[:3], 1):
        print_review(review, i)
    
    print("\n📊 Vector Results:")
    vector_results = vector_search_reviews(client, query, limit=5)
    for i, review in enumerate(vector_results[:3], 1):
        print_review(review, i)
    
    print("\n📊 RRF Results (Hybrid):")
    rrf_results = rrf_search_reviews(client, query, final_limit=5)
    for i, review in enumerate(rrf_results[:3], 1):
        print_review(review, i)
    
    # Analyze overlap
    bm25_ids = set(f"{r['parent_asin']}_{r['timestamp']}" for r in bm25_results[:5])
    vector_ids = set(f"{r['parent_asin']}_{r['timestamp']}" for r in vector_results[:5])
    rrf_ids = set(f"{r['parent_asin']}_{r['timestamp']}" for r in rrf_results[:5])
    
    print("\n📈 Overlap Analysis:")
    print(f"   BM25 ∩ Vector: {len(bm25_ids & vector_ids)} reviews")
    print(f"   BM25 ∩ RRF: {len(bm25_ids & rrf_ids)} reviews")
    print(f"   Vector ∩ RRF: {len(vector_ids & rrf_ids)} reviews")


def test_aspect_search(client):
    """Test aspect-based review search."""
    print_section("TEST 4: Aspect-Based Search")
    
    print("Available aspects:", list(ASPECT_KEYWORDS.keys()))
    print()
    
    aspects = ['comfort', 'fit', 'durability', 'value']
    
    for aspect in aspects:
        print(f"\n🔍 Aspect: {aspect.upper()}")
        print("-" * 40)
        
        results = search_reviews_by_aspect(client, aspect, limit=3)
        
        if results:
            for i, review in enumerate(results, 1):
                print_review(review, i)
        else:
            print("No results found.\n")


def test_aspect_summary(client):
    """Test aspect summary for a specific product."""
    print_section("TEST 5: Product Aspect Summary")
    
    # First, find a product
    products = rrf_search_products(client, "running shoes", final_limit=1)
    
    if not products:
        print("No products found to test aspect summary.")
        return
    
    product = products[0]
    print(f"Product: {product['title'][:60]}...")
    print(f"ASIN: {product['parent_asin']}")
    print()
    
    # Get aspect summary
    aspects = ['comfort', 'fit', 'durability']
    summary = get_aspect_summary(
        client,
        parent_asin=product['parent_asin'],
        aspects=aspects,
        reviews_per_aspect=2
    )
    
    for aspect, reviews in summary.items():
        print(f"\n📋 {aspect.upper()} Reviews:")
        print("-" * 40)
        if reviews:
            for i, review in enumerate(reviews, 1):
                print_review(review, i)
        else:
            print("No reviews found for this aspect.\n")


def test_product_comparison(client):
    """Test comparing products by reviews."""
    print_section("TEST 6: Product Comparison by Reviews")
    
    # Find two products to compare
    products = rrf_search_products(client, "dress shoes", final_limit=2)
    
    if len(products) < 2:
        print("Not enough products found for comparison.")
        return
    
    asins = [p['parent_asin'] for p in products]
    
    print("Comparing products:")
    for i, p in enumerate(products, 1):
        print(f"  {i}. {p['title'][:50]}... (ASIN: {p['parent_asin']})")
    print()
    
    query = "comfortable for long wear"
    print(f"Comparison query: '{query}'")
    print("-" * 40)
    
    comparison = compare_products_by_reviews(
        client,
        product_asins=asins,
        query=query,
        reviews_per_product=2
    )
    
    for asin, reviews in comparison.items():
        product = next((p for p in products if p['parent_asin'] == asin), None)
        title = product['title'][:40] if product else asin
        print(f"\n📦 {title}...")
        if reviews:
            for i, review in enumerate(reviews, 1):
                print_review(review, i)
        else:
            print("No relevant reviews found.\n")


def test_smart_context(client):
    """Test smart review selection for LLM context."""
    print_section("TEST 7: Smart Context Selection for LLM")
    
    # Find a product
    products = rrf_search_products(client, "winter jacket", final_limit=1)
    
    if not products:
        print("No products found to test smart context.")
        return
    
    product = products[0]
    print(f"Product: {product['title'][:60]}...")
    print(f"ASIN: {product['parent_asin']}")
    print()
    
    query = "is it warm enough for cold weather"
    print(f"User query: '{query}'")
    print("-" * 40)
    
    # Get smart reviews
    smart_reviews = get_smart_reviews_for_context(
        client,
        query=query,
        parent_asin=product['parent_asin'],
        max_reviews=5,
        max_chars_per_review=200
    )
    
    print(f"\n🎯 Selected {len(smart_reviews)} reviews for LLM context:")
    print()
    
    total_chars = 0
    for i, review in enumerate(smart_reviews, 1):
        print_review(review, i)
        total_chars += len(review.get('text', ''))
    
    print(f"📊 Total context size: ~{total_chars} characters")
    print(f"   Estimated tokens: ~{total_chars // 4}")


def test_filtered_search(client):
    """Test reviews search with filters."""
    print_section("TEST 8: Filtered Review Search")
    
    # Find a product first
    products = rrf_search_products(client, "sneakers", final_limit=1)
    
    if not products:
        print("No products found.")
        return
    
    product = products[0]
    print(f"Product: {product['title'][:60]}...")
    print(f"ASIN: {product['parent_asin']}")
    print()
    
    query = "comfortable"
    
    # Search with different filters
    print(f"Query: '{query}'")
    print()
    
    print("📊 All reviews (no filter):")
    results = vector_search_reviews(client, query, parent_asin=product['parent_asin'], limit=3)
    for i, r in enumerate(results, 1):
        print(f"   {i}. ★{r['rating']} - {r['text'][:80]}...")
    
    print("\n📊 High-rated only (4+ stars):")
    results = vector_search_reviews(
        client, query,
        parent_asin=product['parent_asin'],
        min_rating=4.0,
        limit=3
    )
    for i, r in enumerate(results, 1):
        print(f"   {i}. ★{r['rating']} - {r['text'][:80]}...")
    
    print("\n📊 Verified purchases only:")
    results = vector_search_reviews(
        client, query,
        parent_asin=product['parent_asin'],
        verified_only=True,
        limit=3
    )
    for i, r in enumerate(results, 1):
        verified = "✓" if r['verified_purchase'] else "✗"
        print(f"   {i}. {verified} ★{r['rating']} - {r['text'][:80]}...")


def main():
    """Main test function."""
    print("\n" + "="*80)
    print(" REVIEW SEMANTIC SEARCH TEST SUITE")
    print("="*80)
    
    # Connect to Weaviate
    try:
        client = weaviate.connect_to_local(
            host=WEAVIATE_CONFIG['host'],
            port=WEAVIATE_CONFIG['port'],
            grpc_port=WEAVIATE_CONFIG['grpc_port']
        )
        print("✓ Connected to Weaviate")
    except Exception as e:
        print(f"✗ Failed to connect to Weaviate: {e}")
        print("\nMake sure Weaviate is running:")
        print("  docker-compose up -d")
        return
    
    try:
        # Run all tests
        test_vector_search(client)
        test_bm25_search(client)
        test_rrf_search(client)
        test_aspect_search(client)
        test_aspect_summary(client)
        test_product_comparison(client)
        test_smart_context(client)
        test_filtered_search(client)
        
        print("\n" + "="*80)
        print(" ✓ ALL TESTS COMPLETED!")
        print("="*80 + "\n")
        
    except Exception as e:
        print(f"\n✗ Error during testing: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        client.close()
        print("✓ Disconnected from Weaviate\n")


if __name__ == "__main__":
    main()
