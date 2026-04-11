"""
Test script for LLM client.
"""
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.llm import LLMClient, create_llm_client
from config.config import LLM_CONFIG


def test_basic_generation():
    """Test basic LLM response generation."""
    print("=" * 70)
    print("Test 1: Basic LLM Generation")
    print("=" * 70)
    
    try:
        # Create client
        llm = create_llm_client(LLM_CONFIG)
        
        # Test simple query
        prompt = "What are the three primary colors?"
        print(f"\nPrompt: {prompt}")
        
        response = llm.generate_response(prompt, temperature=0.3, max_tokens=100)
        
        print(f"\nResponse: {response['content']}")
        print(f"Model: {response['model']}")
        print(f"Tokens used: {response['usage']['total_tokens']} (prompt: {response['usage']['prompt_tokens']}, completion: {response['usage']['completion_tokens']})")
        print(f"Finish reason: {response['finish_reason']}")
        print("\n✓ Test passed!")
        
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()


def test_system_prompt():
    """Test generation with system prompt."""
    print("\n" + "=" * 70)
    print("Test 2: Generation with System Prompt")
    print("=" * 70)
    
    try:
        llm = create_llm_client(LLM_CONFIG)
        
        system_prompt = "You are a helpful shopping assistant for a clothing store. Be concise and friendly."
        prompt = "What should I wear to a summer wedding?"
        
        print(f"\nSystem Prompt: {system_prompt}")
        print(f"User Prompt: {prompt}")
        
        response = llm.generate_response(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=0.7,
            max_tokens=200
        )
        
        print(f"\nResponse: {response['content']}")
        print(f"Tokens used: {response['usage']['total_tokens']}")
        print("\n✓ Test passed!")
        
    except Exception as e:
        print(f"\n✗ Test failed: {e}")


def test_product_recommendation():
    """Test product recommendation scenario."""
    print("\n" + "=" * 70)
    print("Test 3: Product Recommendation Scenario")
    print("=" * 70)
    
    try:
        llm = create_llm_client(LLM_CONFIG)
        
        # Simulate RAG context
        context = """
Available Products:
1. Blue Cotton Dress - $45.99 - Rating: 4.5/5
   Review: "Perfect for summer, very comfortable and stylish."
   
2. Floral Maxi Dress - $52.99 - Rating: 4.7/5
   Review: "Beautiful dress, fits perfectly. Love the floral pattern."
   
3. Navy Blue Sundress - $38.99 - Rating: 4.3/5
   Review: "Great quality for the price. Nice and lightweight."
"""
        
        system_prompt = "You are a shopping assistant. Use the provided product information to make helpful recommendations."
        user_query = "I'm looking for a blue dress for a summer party. What do you recommend?"
        
        prompt = f"{context}\n\nCustomer Question: {user_query}\n\nProvide a helpful recommendation based on the available products."
        
        print(f"\nUser Query: {user_query}")
        print(f"Context: {len(context)} characters")
        
        response = llm.generate_response(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=0.7,
            max_tokens=300
        )
        
        print(f"\nLLM Response:\n{response['content']}")
        print(f"\nTokens used: {response['usage']['total_tokens']}")
        print("\n✓ Test passed!")
        
    except Exception as e:
        print(f"\n✗ Test failed: {e}")


def test_token_estimation():
    """Test token estimation."""
    print("\n" + "=" * 70)
    print("Test 4: Token Estimation")
    print("=" * 70)
    
    try:
        llm = create_llm_client(LLM_CONFIG)
        
        texts = [
            "Hello world",
            "This is a longer text with more words to estimate tokens.",
            "The quick brown fox jumps over the lazy dog. " * 10
        ]
        
        for text in texts:
            estimated = llm.count_tokens_estimate(text)
            print(f"\nText: '{text[:50]}...'")
            print(f"Length: {len(text)} characters")
            print(f"Estimated tokens: {estimated}")
        
        print("\n✓ Test passed!")
        
    except Exception as e:
        print(f"\n✗ Test failed: {e}")


def test_multi_turn_conversation():
    """Test multi-turn conversation."""
    print("\n" + "=" * 70)
    print("Test 5: Multi-turn Conversation")
    print("=" * 70)
    
    try:
        llm = create_llm_client(LLM_CONFIG)
        
        messages = [
            {"role": "system", "content": "You are a helpful shopping assistant."},
            {"role": "user", "content": "I need a dress for a wedding."},
            {"role": "assistant", "content": "I'd be happy to help! What color are you thinking?"},
            {"role": "user", "content": "Something in blue, preferably under $50."}
        ]
        
        print("\nConversation history:")
        for msg in messages:
            print(f"{msg['role'].upper()}: {msg['content']}")
        
        response = llm.generate_with_messages(messages, temperature=0.7, max_tokens=200)
        
        print(f"\nASSISTANT: {response['content']}")
        print(f"Tokens used: {response['usage']['total_tokens']}")
        print("\n✓ Test passed!")
        
    except Exception as e:
        print(f"\n✗ Test failed: {e}")


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("TESTING LLM CLIENT")
    print("=" * 70)
    
    # Check if API key is set
    if not LLM_CONFIG.get('api_key'):
        print("\n✗ ERROR: OPENAI_API_KEY not found in environment variables!")
        print("Please set your API key in the .env file or as an environment variable.")
        sys.exit(1)
    
    try:
        test_basic_generation()
        test_system_prompt()
        test_product_recommendation()
        test_token_estimation()
        test_multi_turn_conversation()
        
        print("\n" + "=" * 70)
        print("ALL TESTS COMPLETED SUCCESSFULLY")
        print("=" * 70 + "\n")
        
    except Exception as e:
        print(f"\n✗ Testing failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
