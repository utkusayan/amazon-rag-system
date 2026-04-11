"""
Test script for context generator module.
"""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'src'))

from weaviate_setup import connect_to_weaviate
from config.config import WEAVIATE_CONFIG
from rag import (
    search_products,
    get_top_reviews,
    build_product_context,
    build_review_context,
    combine_context,
    estimate_token_count,
    build_compact_context
)


def test_product_context():
    """Test building product context."""
    print("="*80)
    print("TEST 1: Build Product Context")
    print("="*80)
    
    client = connect_to_weaviate(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    # Search for products
    products = search_products(client, "blue dress", limit=3)
    
    # Build context
    context = build_product_context(products, max_products=3)
    
    print(f"\n{context}")
    print(f"\nEstimated tokens: {estimate_token_count(context)}")
    
    client.close()


def test_review_context():
    """Test building review context."""
    print("="*80)
    print("TEST 2: Build Review Context")
    print("="*80)
    
    client = connect_to_weaviate(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    # Get a product
    products = search_products(client, "running shoes", limit=1)
    
    if products:
        product = products[0]
        print(f"\nProduct: {product['title'][:60]}...")
        
        # Get reviews
        reviews = get_top_reviews(client, product['parent_asin'], limit=5)
        
        # Build review context
        context = build_review_context(reviews, max_reviews=5)
        
        print(f"\n{context}")
        print(f"\nEstimated tokens: {estimate_token_count(context)}")
    
    client.close()


def test_combined_context():
    """Test combining product and review context."""
    print("="*80)
    print("TEST 3: Combined Product + Review Context")
    print("="*80)
    
    client = connect_to_weaviate(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    # Search for products
    products = search_products(client, "comfortable jacket", limit=2)
    
    # Get reviews for each product
    reviews_by_product = {}
    for product in products:
        parent_asin = product['parent_asin']
        reviews = get_top_reviews(client, parent_asin, limit=3)
        reviews_by_product[parent_asin] = reviews
    
    # Build combined context
    context = combine_context(
        products,
        reviews_by_product,
        max_products=2,
        max_reviews_per_product=3
    )
    
    print(f"\n{context}")
    
    tokens = estimate_token_count(context)
    print(f"\n{'='*60}")
    print(f"Estimated tokens: {tokens}")
    print(f"{'='*60}")
    
    client.close()


def test_compact_context():
    """Test building compact context for token limits."""
    print("="*80)
    print("TEST 4: Compact Context (Token Optimized)")
    print("="*80)
    
    client = connect_to_weaviate(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    # Search for products
    products = search_products(client, "dress shoes", limit=3)
    
    # Get reviews for each product
    reviews_by_product = {}
    for product in products:
        parent_asin = product['parent_asin']
        reviews = get_top_reviews(client, parent_asin, limit=2)
        reviews_by_product[parent_asin] = reviews
    
    # Build compact context (limit to 300 tokens)
    context, token_count = build_compact_context(
        products,
        reviews_by_product,
        max_tokens=300
    )
    
    print(f"\n{context}")
    print(f"\n{'='*60}")
    print(f"Estimated tokens: {token_count} / 300 max")
    print(f"{'='*60}")
    
    client.close()


def test_token_truncation():
    """Test context truncation to token limits."""
    print("="*80)
    print("TEST 5: Context Truncation")
    print("="*80)
    
    client = connect_to_weaviate(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    # Search for products
    products = search_products(client, "jacket", limit=3)
    
    # Get reviews
    reviews_by_product = {}
    for product in products:
        parent_asin = product['parent_asin']
        reviews = get_top_reviews(client, parent_asin, limit=5)
        reviews_by_product[parent_asin] = reviews
    
    # Build full context
    full_context = combine_context(products, reviews_by_product, max_products=3, max_reviews_per_product=5)
    
    print(f"\nFull context tokens: {estimate_token_count(full_context)}")
    
    # Truncate to 200 tokens
    from rag.context_generator import truncate_context_to_tokens
    truncated = truncate_context_to_tokens(full_context, max_tokens=200)
    
    print(f"Truncated context tokens: {estimate_token_count(truncated)}")
    print(f"\nTruncated Context:")
    print(truncated)
    
    client.close()


def main():
    """Run all tests."""
    print("\n" + "="*80)
    print("CONTEXT GENERATOR MODULE TESTS")
    print("="*80 + "\n")
    
    test_product_context()
    print("\n")
    
    test_review_context()
    print("\n")
    
    test_combined_context()
    print("\n")
    
    test_compact_context()
    print("\n")
    
    test_token_truncation()
    
    print("\n" + "="*80)
    print("ALL TESTS COMPLETE!")
    print("="*80)


if __name__ == "__main__":
    main()
