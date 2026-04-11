"""
Test script for RAG system orchestrator.
"""
import sys
import os

# Add parent directory to path to import src modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import weaviate
from src.rag.rag_system import RAGSystem


def connect_to_weaviate():
    """Connect to local Weaviate instance."""
    client = weaviate.connect_to_local(
        host="localhost",
        port=8079,
        grpc_port=50051
    )
    return client


def test_greeting():
    """Test greeting handling."""
    print("=" * 60)
    print("Test 1: Greeting Handling")
    print("=" * 60)
    
    client = connect_to_weaviate()
    rag = RAGSystem(client)
    
    queries = ["hello", "hi there", "hey"]
    
    for query in queries:
        response = rag.process_query(query)
        print(f"Query: '{query}'")
        print(f"Type: {response['type']}")
        print(f"Response: {response['response'][:100]}...")
        print()
    
    client.close()


def test_thank_you():
    """Test thank you handling."""
    print("=" * 60)
    print("Test 2: Thank You Handling")
    print("=" * 60)
    
    client = connect_to_weaviate()
    rag = RAGSystem(client)
    
    queries = ["thanks", "thank you", "thanks for the help"]
    
    for query in queries:
        response = rag.process_query(query)
        print(f"Query: '{query}'")
        print(f"Type: {response['type']}")
        print(f"Response: {response['response']}")
        print()
    
    client.close()


def test_faq():
    """Test FAQ handling."""
    print("=" * 60)
    print("Test 3: FAQ Handling")
    print("=" * 60)
    
    client = connect_to_weaviate()
    rag = RAGSystem(client)
    
    queries = [
        "what is the return policy",
        "how do I track my order",
        "what payment methods do you accept"
    ]
    
    for query in queries:
        response = rag.process_query(query)
        print(f"Query: '{query}'")
        print(f"Type: {response['type']}")
        print(f"Response: {response['response'][:100]}...")
        print()
    
    client.close()


def test_product_search():
    """Test product search."""
    print("=" * 60)
    print("Test 4: Product Search")
    print("=" * 60)
    
    client = connect_to_weaviate()
    rag = RAGSystem(client, max_products=2, max_reviews_per_product=3)
    
    query = "comfortable blue dress"
    response = rag.process_query(query)
    
    print(f"Query: '{query}'")
    print(f"Type: {response['type']}")
    print(f"Response: {response['response']}")
    print(f"Products found: {response['total_results']}")
    print(f"Token count: {response['token_count']}")
    print()
    
    # Show first product
    if response['products']:
        product = response['products'][0]
        print(f"First Product:")
        print(f"  Title: {product['title'][:60]}...")
        print(f"  Price: ${product['price']:.2f}")
        print(f"  Rating: {product['average_rating']:.1f}/5.0")
        
        # Show first review
        reviews = response['reviews_by_product'].get(product['parent_asin'], [])
        if reviews:
            review = reviews[0]
            print(f"  Top Review: {review['text'][:100]}...")
            print(f"  Review Rating: {review['rating']}/5")
    
    print()
    client.close()


def test_filtered_search():
    """Test filtered product search."""
    print("=" * 60)
    print("Test 5: Filtered Product Search")
    print("=" * 60)
    
    client = connect_to_weaviate()
    rag = RAGSystem(client, max_products=2, max_reviews_per_product=2)
    
    query = "running shoes under $60 with 4.5+ stars"
    response = rag.process_query(query)
    
    print(f"Query: '{query}'")
    print(f"Type: {response['type']}")
    print(f"Response: {response['response']}")
    print(f"Products found: {response['total_results']}")
    print()
    
    # Show filters applied
    params = response['query_info']
    print(f"Filters applied:")
    print(f"  Search keywords: {params['search_keywords']}")
    print(f"  Max price: ${params['max_price']}")
    print(f"  Min rating: {params['min_rating']}")
    print()
    
    # Show products
    for i, product in enumerate(response['products'], 1):
        print(f"{i}. {product['title'][:50]}...")
        print(f"   Price: ${product['price']:.2f}, Rating: {product['average_rating']:.1f}/5.0")
    
    print()
    client.close()


def test_no_results():
    """Test query with no results."""
    print("=" * 60)
    print("Test 6: No Results Handling")
    print("=" * 60)
    
    client = connect_to_weaviate()
    rag = RAGSystem(client)
    
    query = "xyzabc123nonsense product"
    response = rag.process_query(query)
    
    print(f"Query: '{query}'")
    print(f"Type: {response['type']}")
    print(f"Response: {response['response']}")
    print()
    
    client.close()


def test_formatted_display():
    """Test formatted response display."""
    print("=" * 60)
    print("Test 7: Formatted Display")
    print("=" * 60)
    
    client = connect_to_weaviate()
    rag = RAGSystem(client, max_products=2, max_reviews_per_product=2)
    
    query = "wireless headphones"
    response = rag.process_query(query)
    
    print(f"Query: '{query}'")
    print()
    print("Formatted Output:")
    print("-" * 60)
    formatted = rag.format_response_for_display(response)
    print(formatted)
    
    client.close()


def test_compact_mode():
    """Test compact context mode."""
    print("=" * 60)
    print("Test 8: Compact Mode")
    print("=" * 60)
    
    client = connect_to_weaviate()
    
    # Standard mode
    rag_standard = RAGSystem(client, max_products=3, use_compact_mode=False)
    response_standard = rag_standard.process_query("blue dress")
    
    # Compact mode
    rag_compact = RAGSystem(client, max_products=3, use_compact_mode=True, max_context_tokens=300)
    response_compact = rag_compact.process_query("blue dress")
    
    print(f"Standard mode tokens: {response_standard.get('token_count', 'N/A')}")
    print(f"Compact mode tokens: {response_compact.get('token_count', 'N/A')}")
    print()
    
    client.close()


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("TESTING RAG SYSTEM ORCHESTRATOR")
    print("=" * 60 + "\n")
    
    try:
        test_greeting()
        test_thank_you()
        test_faq()
        test_product_search()
        test_filtered_search()
        test_no_results()
        test_formatted_display()
        test_compact_mode()
        
        print("=" * 60)
        print("ALL TESTS COMPLETED SUCCESSFULLY")
        print("=" * 60)
    except Exception as e:
        print(f"\nError during testing: {e}")
        import traceback
        traceback.print_exc()
