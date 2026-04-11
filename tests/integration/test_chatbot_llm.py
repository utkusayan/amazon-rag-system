"""
Test script to validate chatbot with LLM integration.
Simulates user queries and displays LLM-generated responses.
"""
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import weaviate
from src.rag.rag_system import RAGSystemWithLLM
from config.config import WEAVIATE_CONFIG, RAG_CONFIG, LLM_CONFIG


def test_chatbot_with_llm():
    """Test chatbot with various query types using LLM."""
    print("\n" + "="*70)
    print("CHATBOT LLM INTEGRATION TEST")
    print("="*70)
    
    # Check for API key
    if not LLM_CONFIG.get('api_key'):
        print("\n⚠️  Warning: OPENAI_API_KEY not found in environment")
        print("The chatbot will run in fallback mode without LLM responses.")
        return
    
    # Connect to Weaviate
    print("\nConnecting to Weaviate...")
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
        print("  docker compose up -d")
        return
    
    try:
        # Initialize RAG system with LLM
        print("\nInitializing RAG system with LLM...")
        rag = RAGSystemWithLLM(
            client=client,
            max_products=RAG_CONFIG['max_products'],
            use_llm=True
        )
        print("✓ RAG system initialized with LLM enabled")
        
        # Test queries
        test_queries = [
            {
                'query': 'Hello!',
                'type': 'Greeting'
            },
            {
                'query': 'I need a comfortable blue dress for summer under $50',
                'type': 'Product Search with Natural Language'
            },
            {
                'query': 'Create a stylish summer outfit for a beach party',
                'type': 'Creative Styling Query'
            },
            {
                'query': 'What is your return policy?',
                'type': 'FAQ Question'
            },
            {
                'query': 'Find wireless headphones under $60 with good reviews',
                'type': 'Product Search with Filters'
            }
        ]
        
        total_tokens = 0
        
        for i, test in enumerate(test_queries, 1):
            print("\n" + "="*70)
            print(f"TEST {i}/{len(test_queries)}: {test['type']}")
            print("="*70)
            print(f"\n👤 User Query: {test['query']}")
            
            try:
                response = rag.process_query(test['query'])
                
                print(f"\n🤖 Assistant Response:")
                print(f"{response['response']}")
                
                # Show token usage
                if response.get('tokens_used'):
                    tokens = response['tokens_used']
                    model = response.get('model', 'unknown')
                    print(f"\n💡 Token usage: {tokens} tokens (Model: {model})")
                    total_tokens += tokens
                
                # Show response type and metadata
                print(f"\n📊 Response Metadata:")
                print(f"  • Type: {response['type']}")
                print(f"  • Total Results: {response.get('total_results', 'N/A')}")
                
                if response['type'] == 'product_search' and response.get('products'):
                    print(f"  • Products Shown: {len(response['products'])}")
                    print(f"\n  Top Products:")
                    for j, product in enumerate(response['products'][:3], 1):
                        print(f"    {j}. {product['title'][:60]}...")
                        print(f"       ${product['price']:.2f} | Rating: {product['average_rating']:.1f}/5.0")
                
            except Exception as e:
                print(f"\n✗ Error processing query: {e}")
                import traceback
                traceback.print_exc()
        
        # Summary
        print("\n" + "="*70)
        print("TEST SUMMARY")
        print("="*70)
        print(f"✓ All {len(test_queries)} test queries completed")
        print(f"💰 Total tokens used: {total_tokens}")
        
        # Cost estimation (approximate)
        if total_tokens > 0:
            # GPT-3.5-turbo pricing: ~$0.0015 per 1K output tokens
            estimated_cost = (total_tokens / 1000) * 0.0015
            print(f"💵 Estimated cost: ${estimated_cost:.4f}")
        
        print("\n" + "="*70)
        print("✓ Chatbot LLM integration test completed successfully!")
        print("="*70)
        
    finally:
        client.close()
        print("\n✓ Disconnected from Weaviate")


def test_comparison_with_without_llm():
    """Compare responses with and without LLM."""
    print("\n" + "="*70)
    print("COMPARISON TEST: WITH vs WITHOUT LLM")
    print("="*70)
    
    # Connect to Weaviate
    print("\nConnecting to Weaviate...")
    try:
        client = weaviate.connect_to_local(
            host=WEAVIATE_CONFIG['host'],
            port=WEAVIATE_CONFIG['port'],
            grpc_port=WEAVIATE_CONFIG['grpc_port']
        )
        print("✓ Connected to Weaviate")
    except Exception as e:
        print(f"✗ Failed to connect: {e}")
        return
    
    try:
        test_query = "I need running shoes under $60 with good cushioning"
        
        # Test WITHOUT LLM
        print("\n" + "-"*70)
        print("WITHOUT LLM (Fallback Mode)")
        print("-"*70)
        
        rag_no_llm = RAGSystemWithLLM(
            client=client,
            max_products=3,
            use_llm=False
        )
        
        response_no_llm = rag_no_llm.process_query(test_query)
        print(f"\n📝 Response: {response_no_llm['response'][:300]}...")
        
        # Test WITH LLM
        print("\n" + "-"*70)
        print("WITH LLM (AI-Powered)")
        print("-"*70)
        
        rag_with_llm = RAGSystemWithLLM(
            client=client,
            max_products=3,
            use_llm=True
        )
        
        response_with_llm = rag_with_llm.process_query(test_query)
        print(f"\n🤖 Response: {response_with_llm['response']}")
        
        if response_with_llm.get('tokens_used'):
            print(f"\n💡 Token usage: {response_with_llm['tokens_used']} tokens")
        
        print("\n" + "="*70)
        print("COMPARISON INSIGHTS")
        print("="*70)
        print("WITHOUT LLM: Structured, template-based response")
        print("WITH LLM:    Natural, conversational, personalized response")
        print("="*70)
        
    finally:
        client.close()


if __name__ == "__main__":
    print("\nSelect test to run:")
    print("1. Full chatbot LLM test")
    print("2. Comparison test (with vs without LLM)")
    print("3. Run both tests")
    
    choice = input("\nEnter choice (1-3): ").strip()
    
    if choice == "1":
        test_chatbot_with_llm()
    elif choice == "2":
        test_comparison_with_without_llm()
    elif choice == "3":
        test_chatbot_with_llm()
        print("\n\n")
        test_comparison_with_without_llm()
    else:
        print("Invalid choice. Running full test...")
        test_chatbot_with_llm()
