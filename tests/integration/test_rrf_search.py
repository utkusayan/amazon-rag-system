"""
Test script for RRF (Reciprocal Rank Fusion) search implementation.
Compares BM25, Vector, and RRF search methods.
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import weaviate
from src.rag.product_search import (
    bm25_search_products,
    vector_search_products,
    rrf_search_products
)
from config.config import WEAVIATE_CONFIG


def print_results(title: str, products: list):
    """Print search results in a formatted way."""
    print(f"\n{'='*80}")
    print(f"{title}")
    print(f"{'='*80}")
    
    if not products:
        print("No results found.")
        return
    
    for i, product in enumerate(products[:5], 1):
        print(f"\n{i}. {product['title']}")
        print(f"   Price: ${product['price']:.2f}")
        print(f"   Rating: {product['average_rating']:.1f}/5.0 ({product['rating_number']} ratings)")
        print(f"   ASIN: {product['parent_asin']}")


def compare_search_methods(client, query: str):
    """Compare all three search methods for a given query."""
    print(f"\n{'#'*80}")
    print(f"Testing Query: '{query}'")
    print(f"{'#'*80}")
    
    # BM25 Search
    print("\n🔍 Running BM25 keyword search...")
    bm25_results = bm25_search_products(client, query, limit=10)
    print_results("BM25 KEYWORD SEARCH RESULTS", bm25_results)
    
    # Vector Search
    print("\n🧠 Running Vector semantic search...")
    vector_results = vector_search_products(client, query, limit=10)
    print_results("VECTOR SEMANTIC SEARCH RESULTS", vector_results)
    
    # RRF Search
    print("\n⚡ Running RRF hybrid search...")
    rrf_results = rrf_search_products(client, query, fetch_limit=100, final_limit=10)
    print_results("RRF HYBRID SEARCH RESULTS", rrf_results)
    
    # Analyze overlap
    bm25_asins = set(p['parent_asin'] for p in bm25_results[:5])
    vector_asins = set(p['parent_asin'] for p in vector_results[:5])
    rrf_asins = set(p['parent_asin'] for p in rrf_results[:5])
    
    print(f"\n{'='*80}")
    print("OVERLAP ANALYSIS (Top 5 results)")
    print(f"{'='*80}")
    print(f"BM25 ∩ Vector: {len(bm25_asins & vector_asins)} products")
    print(f"BM25 ∩ RRF: {len(bm25_asins & rrf_asins)} products")
    print(f"Vector ∩ RRF: {len(vector_asins & rrf_asins)} products")
    print(f"All three: {len(bm25_asins & vector_asins & rrf_asins)} products")


def test_rrf_k_values(client, query: str):
    """Test different k values for RRF."""
    print(f"\n{'#'*80}")
    print(f"Testing Different RRF K Values")
    print(f"Query: '{query}'")
    print(f"{'#'*80}")
    
    k_values = [20, 60, 100]
    
    for k in k_values:
        print(f"\n🔬 Testing k={k}...")
        results = rrf_search_products(client, query, k=k, fetch_limit=100, final_limit=10)
        print_results(f"RRF Results (k={k})", results[:3])


def test_with_filters(client):
    """Test RRF with filters."""
    print(f"\n{'#'*80}")
    print(f"Testing RRF with Filters")
    print(f"{'#'*80}")
    
    query = "comfortable running shoes"
    
    print(f"\nQuery: '{query}'")
    print("Filters: Price < $100, Rating >= 4.0")
    
    results = rrf_search_products(
        client,
        query=query,
        max_price=100.0,
        min_rating=4.0,
        fetch_limit=100,
        final_limit=10
    )
    
    print_results("RRF SEARCH WITH FILTERS", results)


def main():
    """Main test function."""
    print("\n" + "="*80)
    print("RRF (RECIPROCAL RANK FUSION) SEARCH TEST")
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
        # Test queries
        test_queries = [
            "comfortable running shoes",
            "summer dress blue",
            "wireless headphones for gym",
            "warm winter coat",
            "elegant black dress for party"
        ]
        
        # Run comparison for each query
        for query in test_queries[:2]:  # Test first 2 queries
            compare_search_methods(client, query)
        
        # Test different k values
        test_rrf_k_values(client, "comfortable running shoes")
        
        # Test with filters
        test_with_filters(client)
        
        print("\n" + "="*80)
        print("✓ All tests completed!")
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
