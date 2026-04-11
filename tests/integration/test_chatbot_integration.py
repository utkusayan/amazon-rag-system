"""
Automated test for chatbot functionality.
"""
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import weaviate
from src.rag.rag_system import RAGSystem
from config.config import WEAVIATE_CONFIG, RAG_CONFIG


def test_chatbot_scenarios():
    """Test various chatbot scenarios."""
    print("=" * 70)
    print("CHATBOT INTEGRATION TEST")
    print("=" * 70)
    
    # Connect to Weaviate
    print("\nConnecting to Weaviate...")
    client = weaviate.connect_to_local(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    print("✓ Connected successfully!")
    
    # Initialize RAG system
    rag = RAGSystem(
        client=client,
        max_products=RAG_CONFIG['max_products'],
        max_reviews_per_product=RAG_CONFIG['max_reviews_per_product'],
        max_context_tokens=RAG_CONFIG['max_context_tokens'],
        min_rating_default=RAG_CONFIG['min_rating_default'],
        search_limit=RAG_CONFIG['search_limit'],
        use_compact_mode=RAG_CONFIG['use_compact_mode']
    )
    
    # Test scenarios
    scenarios = [
        {
            'name': 'Greeting',
            'query': 'hello',
            'expected_type': 'greeting'
        },
        {
            'name': 'Simple Product Search',
            'query': 'blue dress',
            'expected_type': 'product_search'
        },
        {
            'name': 'Filtered Product Search',
            'query': 'running shoes under $60 with 4+ stars',
            'expected_type': 'product_search'
        },
        {
            'name': 'FAQ - Return Policy',
            'query': 'what is the return policy',
            'expected_type': 'faq'
        },
        {
            'name': 'FAQ - Shipping',
            'query': 'how long does shipping take',
            'expected_type': 'faq'
        },
        {
            'name': 'Thank You',
            'query': 'thanks for your help',
            'expected_type': 'thank_you'
        },
    ]
    
    results = []
    for scenario in scenarios:
        print(f"\n{'='*70}")
        print(f"Test: {scenario['name']}")
        print(f"{'='*70}")
        print(f"Query: '{scenario['query']}'")
        
        response = rag.process_query(scenario['query'])
        
        print(f"Response Type: {response['type']}")
        print(f"Expected Type: {scenario['expected_type']}")
        
        success = response['type'] == scenario['expected_type']
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"\nStatus: {status}")
        
        if response['type'] == 'product_search':
            print(f"Products Found: {response.get('total_results', 0)}")
            print(f"Token Count: {response.get('token_count', 0)}")
            if response.get('products'):
                print(f"\nFirst Product:")
                product = response['products'][0]
                print(f"  Title: {product['title'][:60]}...")
                print(f"  Price: ${product['price']:.2f}")
                print(f"  Rating: {product['average_rating']:.1f}/5.0")
        else:
            print(f"Response: {response['response'][:100]}...")
        
        results.append({
            'scenario': scenario['name'],
            'success': success
        })
    
    # Summary
    print(f"\n{'='*70}")
    print("TEST SUMMARY")
    print(f"{'='*70}")
    
    passed = sum(1 for r in results if r['success'])
    total = len(results)
    
    for result in results:
        status = "✓" if result['success'] else "✗"
        print(f"{status} {result['scenario']}")
    
    print(f"\n{passed}/{total} tests passed ({100*passed/total:.1f}%)")
    print(f"{'='*70}\n")
    
    # Cleanup
    client.close()
    print("✓ Disconnected from Weaviate\n")
    
    return passed == total


if __name__ == "__main__":
    try:
        success = test_chatbot_scenarios()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n✗ Error during testing: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
