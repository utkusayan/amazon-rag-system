"""
Test script for LLM-enhanced RAG system.
"""
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import weaviate
from src.rag import RAGSystemWithLLM
from config.config import WEAVIATE_CONFIG, RAG_CONFIG, LLM_CONFIG


def test_llm_product_search():
    """Test product search with LLM response generation."""
    print("=" * 70)
    print("Test 1: LLM Product Search")
    print("=" * 70)
    
    # Connect to Weaviate
    client = weaviate.connect_to_local(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    try:
        # Initialize RAG system with LLM
        rag = RAGSystemWithLLM(
            client=client,
            max_products=3,
            max_reviews_per_product=3,
            use_llm=True
        )
        
        query = "I need a comfortable blue dress for summer under $50"
        print(f"\nQuery: {query}")
        
        response = rag.process_query(query)
        
        print(f"\nType: {response['type']}")
        print(f"\nLLM Response:\n{response['response']}")
        print(f"\nProducts found: {response.get('total_results', 0)}")
        print(f"Tokens used: {response.get('tokens_used', 0)}")
        print(f"Model: {response.get('model', 'N/A')}")
        
        if response.get('products'):
            print(f"\nProducts returned:")
            for i, product in enumerate(response['products'], 1):
                print(f"  {i}. {product['title'][:50]}... - ${product['price']:.2f}")
        
        print("\n✓ Test completed!")
        
    finally:
        client.close()


def test_llm_creative_query():
    """Test creative styling query with LLM."""
    print("\n" + "=" * 70)
    print("Test 2: LLM Creative Styling Query")
    print("=" * 70)
    
    client = weaviate.connect_to_local(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    try:
        rag = RAGSystemWithLLM(
            client=client,
            max_products=5,
            max_reviews_per_product=2,
            use_llm=True
        )
        
        query = "Create a stylish summer look for a woman for a beach party"
        print(f"\nQuery: {query}")
        
        response = rag.process_query(query)
        
        print(f"\nType: {response['type']}")
        print(f"\nLLM Response:\n{response['response']}")
        print(f"\nTokens used: {response.get('tokens_used', 0)}")
        print(f"Model: {response.get('model', 'N/A')}")
        
        print("\n✓ Test completed!")
        
    finally:
        client.close()


def test_llm_faq():
    """Test FAQ with LLM response."""
    print("\n" + "=" * 70)
    print("Test 3: LLM FAQ Response")
    print("=" * 70)
    
    client = weaviate.connect_to_local(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    try:
        rag = RAGSystemWithLLM(
            client=client,
            use_llm=True
        )
        
        query = "I received a dress but it doesn't fit. Can I return it and get my money back?"
        print(f"\nQuery: {query}")
        
        response = rag.process_query(query)
        
        print(f"\nType: {response['type']}")
        print(f"\nLLM Response:\n{response['response']}")
        print(f"\nTokens used: {response.get('tokens_used', 0)}")
        print(f"Model: {response.get('model', 'N/A')}")
        
        print("\n✓ Test completed!")
        
    finally:
        client.close()


def test_comparison_with_without_llm():
    """Compare responses with and without LLM."""
    print("\n" + "=" * 70)
    print("Test 4: Comparison - With vs Without LLM")
    print("=" * 70)
    
    client = weaviate.connect_to_local(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    try:
        query = "running shoes under $60 with good ratings"
        print(f"\nQuery: {query}\n")
        
        # Without LLM
        print("-" * 70)
        print("WITHOUT LLM:")
        print("-" * 70)
        
        rag_no_llm = RAGSystemWithLLM(
            client=client,
            max_products=2,
            max_reviews_per_product=2,
            use_llm=False
        )
        
        response_no_llm = rag_no_llm.process_query(query)
        print(f"\n{response_no_llm['response'][:300]}...")
        print(f"\nTokens used: {response_no_llm.get('tokens_used', 0)}")
        
        # With LLM
        print("\n" + "-" * 70)
        print("WITH LLM:")
        print("-" * 70)
        
        rag_with_llm = RAGSystemWithLLM(
            client=client,
            max_products=2,
            max_reviews_per_product=2,
            use_llm=True
        )
        
        response_with_llm = rag_with_llm.process_query(query)
        print(f"\n{response_with_llm['response']}")
        print(f"\nTokens used: {response_with_llm.get('tokens_used', 0)}")
        print(f"Model: {response_with_llm.get('model', 'N/A')}")
        
        print("\n✓ Test completed!")
        
    finally:
        client.close()


def test_greetings_and_special():
    """Test greetings and special cases."""
    print("\n" + "=" * 70)
    print("Test 5: Greetings and Special Cases")
    print("=" * 70)
    
    client = weaviate.connect_to_local(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    try:
        rag = RAGSystemWithLLM(client=client, use_llm=True)
        
        test_queries = [
            "hello",
            "thanks for your help",
            "xyz123nonsense"
        ]
        
        for query in test_queries:
            print(f"\nQuery: '{query}'")
            response = rag.process_query(query)
            print(f"Type: {response['type']}")
            print(f"Response: {response['response'][:100]}...")
            print(f"Tokens: {response.get('tokens_used', 0)}")
        
        print("\n✓ Test completed!")
        
    finally:
        client.close()


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("TESTING LLM-ENHANCED RAG SYSTEM")
    print("=" * 70)
    
    # Check if API key is set
    if not LLM_CONFIG.get('api_key'):
        print("\n✗ ERROR: OPENAI_API_KEY not found!")
        print("Please set your API key in the .env file.")
        sys.exit(1)
    
    try:
        test_llm_product_search()
        test_llm_creative_query()
        test_llm_faq()
        test_comparison_with_without_llm()
        test_greetings_and_special()
        
        print("\n" + "=" * 70)
        print("ALL TESTS COMPLETED SUCCESSFULLY")
        print("=" * 70 + "\n")
        
    except Exception as e:
        print(f"\n✗ Testing failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
