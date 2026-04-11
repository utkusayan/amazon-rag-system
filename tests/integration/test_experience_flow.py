"""
Test script for the experience query flow.
Tests the review-first search flow where reviews are searched with BM25
and products are fetched based on review results.
Covers all product attribute questions (comfort, fit, durability, etc.)
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from config.config import WEAVIATE_CONFIG
from src.weaviate_setup.connection import connect_to_weaviate
from src.rag.query_router import route_query, detect_query_type, detect_aspect, get_query_intent
from src.rag.review_retriever import (
    enhanced_bm25_search_reviews,
    search_reviews_for_experience,
    search_reviews_by_aspect_bm25,
    bm25_search_reviews
)
from src.rag.product_search import get_products_by_asins

def test_query_routing():
    """Test query routing for different query types."""
    print("\n" + "="*60)
    print("TEST 1: Query Routing")
    print("="*60)
    
    test_queries = [
        # Experience queries (including all attribute questions)
        ("Is it comfortable for all day wear?", "experience"),
        ("Does it run small?", "experience"),
        ("What do customers think about the quality?", "experience"),
        ("Is it worth the money?", "experience"),
        
        # Experience queries with specific aspects
        ("comfortable shoes", "experience"),
        ("durable sneakers", "experience"),
        ("true to size boots", "experience"),
        
        # Product queries (should NOT be experience)
        ("show me red dresses", "product"),
        ("find summer sandals under $50", "product"),
        ("best running shoes", "product"),
    ]
    
    for query, expected_type in test_queries:
        detected_type = detect_query_type(query)
        detected_aspect = detect_aspect(query)
        intent = get_query_intent(query)
        
        status = "OK" if detected_type == expected_type else "FAIL"
        print(f"\n[{status}] Query: '{query}'")
        print(f"   Expected: {expected_type}")
        print(f"   Detected: {detected_type}")
        print(f"   Aspect: {detected_aspect}")
        print(f"   Strategy: {intent['search_strategy']}")


def test_review_bm25_search():
    """Test BM25 search on reviews."""
    print("\n" + "="*60)
    print("TEST 2: Review BM25 Search")
    print("="*60)
    
    client = connect_to_weaviate(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    try:
        # Test basic BM25 search
        print("\n--- Basic BM25 Search ---")
        reviews = bm25_search_reviews(
            client=client,
            query="comfortable soft cushion support",
            limit=5
        )
        print(f"Found {len(reviews)} reviews for 'comfortable soft cushion support'")
        for i, r in enumerate(reviews[:3], 1):
            print(f"  {i}. Rating: {r['rating']}★ - {r['text'][:80]}...")
        
        # Test enhanced BM25 with aspect expansion
        print("\n--- Enhanced BM25 with Aspect Expansion ---")
        reviews = enhanced_bm25_search_reviews(
            client=client,
            query="shoes",
            aspect="comfort",
            limit=5
        )
        print(f"Found {len(reviews)} reviews for 'shoes' with comfort aspect")
        for i, r in enumerate(reviews[:3], 1):
            print(f"  {i}. Rating: {r['rating']}★ - {r['text'][:80]}...")
        
    finally:
        client.close()


def test_experience_search_flow():
    """Test the full experience search flow."""
    print("\n" + "="*60)
    print("TEST 3: Experience Search Flow (Review-First)")
    print("="*60)
    
    client = connect_to_weaviate(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    try:
        # Test experience search
        print("\n--- Experience Search: 'comfortable for walking' ---")
        reviews, unique_asins = search_reviews_for_experience(
            client=client,
            query="comfortable for walking all day",
            limit=10
        )
        print(f"Found {len(reviews)} reviews from {len(unique_asins)} unique products")
        
        if unique_asins:
            print(f"Unique ASINs: {unique_asins[:5]}...")
            
            # Fetch products for these ASINs
            products = get_products_by_asins(client, unique_asins[:5])
            print(f"\nFetched {len(products)} products:")
            for p in products[:3]:
                print(f"  - {p['title'][:50]}... (${p['price']:.2f})")
        
        # Show sample reviews
        print("\nSample Reviews:")
        for i, r in enumerate(reviews[:3], 1):
            print(f"  {i}. [{r['parent_asin']}] {r['rating']}★: {r['text'][:100]}...")
        
    finally:
        client.close()


def test_aspect_search_flow():
    """Test the aspect-specific search flow."""
    print("\n" + "="*60)
    print("TEST 4: Aspect Search Flow")
    print("="*60)
    
    client = connect_to_weaviate(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    try:
        aspects_to_test = ['comfort', 'fit', 'durability']
        
        for aspect in aspects_to_test:
            print(f"\n--- Aspect Search: '{aspect}' ---")
            reviews, unique_asins = search_reviews_by_aspect_bm25(
                client=client,
                aspect=aspect,
                additional_query="shoes",
                limit=10
            )
            print(f"Found {len(reviews)} reviews from {len(unique_asins)} products")
            
            if reviews:
                # Show rating distribution
                ratings = [r['rating'] for r in reviews]
                avg_rating = sum(ratings) / len(ratings)
                print(f"Average rating in results: {avg_rating:.1f}★")
                
                # Sample review
                print(f"Sample: {reviews[0]['text'][:100]}...")
        
    finally:
        client.close()


def test_full_rag_experience():
    """Test the full RAG system with experience queries."""
    print("\n" + "="*60)
    print("TEST 5: Full RAG System with Experience Query")
    print("="*60)
    
    client = connect_to_weaviate(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    try:
        from src.rag.rag_system import RAGSystemWithLLM
        
        # Initialize RAG system WITHOUT LLM (for testing)
        rag = RAGSystemWithLLM(
            client=client,
            use_llm=False,  # Disable LLM for this test
            max_products=3,
            max_reviews_per_product=3
        )
        
        test_queries = [
            "Is it comfortable for all day wear?",
            "Does it run small?",
            "comfortable walking shoes",
        ]
        
        for query in test_queries:
            print(f"\n--- Query: '{query}' ---")
            result = rag.process_query(query)
            
            print(f"Type: {result['type']}")
            print(f"Products found: {len(result.get('products', []))}")
            
            if 'reviews' in result:
                print(f"Reviews found: {len(result['reviews'])}")
            
            if 'detected_aspect' in result and result['detected_aspect']:
                print(f"Detected aspect: {result['detected_aspect']}")
            
            print(f"\nResponse preview:\n{result['response'][:300]}...")
        
    finally:
        client.close()


if __name__ == '__main__':
    print("="*60)
    print("EXPERIENCE/ASPECT FLOW INTEGRATION TEST")
    print("="*60)
    print("Testing the new review-first flow where:")
    print("- Reviews are searched with BM25 (no vectorization)")
    print("- Products are fetched based on review results")
    print("- Context emphasizes customer experiences")
    
    try:
        test_query_routing()
        test_review_bm25_search()
        test_experience_search_flow()
        test_aspect_search_flow()
        test_full_rag_experience()
        
        print("\n" + "="*60)
        print("ALL TESTS COMPLETED!")
        print("="*60)
        
    except Exception as e:
        print(f"\n[ERROR]: {e}")
        import traceback
        traceback.print_exc()
