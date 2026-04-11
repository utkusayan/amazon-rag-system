#!/usr/bin/env python3
"""
Test script for LLM-based Query Router.

Tests both rule-based (fast) and LLM-based (accurate) classification.

Run with: python scripts/test_query_router_demo.py
"""
import sys
import os
import time

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.rag.query_router_llm import (
    quick_pattern_match,
    LLMQueryRouter,
    detect_query_type_with_confidence,
    initialize_router
)


# Test cases organized by category
TEST_CASES = {
    'greeting': [
        "hi",
        "hello",
        "hey",
        "what's up",
        "whats up",
        "how are you",
        "yo",
        "good morning",
        "hiya",
        "howdy",
        "sup",
        "how's it going",
    ],
    'thanks': [
        "thanks",
        "thank you",
        "thx",
        "ty",
        "appreciate it",
        "thanks so much",
        "cheers",
    ],
    'goodbye': [
        "bye",
        "goodbye",
        "see you",
        "later",
        "take care",
        "cya",
    ],
    'chitchat': [
        "ok",
        "okay",
        "cool",
        "nice",
        "awesome",
        "got it",
        "who are you",
        "are you a bot",
        "what can you do",
        "yes",
        "no",
        "sure",
        "alright",
    ],
    'faq': [
        "what is the return policy",
        "how do i track my order",
        "shipping options",
        "payment methods",
        "refund status",
    ],
    'product': [
        "find running shoes",
        "show me blue dresses",
        "comfortable walking shoes under $80",
        "nike sneakers",
        "best rated headphones",
        "I need a jacket for winter",
    ],
    'comparison': [
        "nike vs adidas",
        "compare nike and reebok",
        "which is better puma or nike",
        "nike versus adidas running shoes",
    ],
    'creative': [
        "create a summer outfit",
        "style me for a party",
        "put together a beach look",
        "outfit for a wedding",
    ],
    'experience': [
        "is it comfortable",
        "does it run small",
        "what do customers say about the fit",
        "is the quality good",
    ],
    'ambiguous': [
        "xyz",
        "asdfgh",
        "hmm",
        "idk",
        "???",
    ],
}


def test_quick_pattern_matching():
    """Test the fast rule-based pattern matching."""
    print("=" * 70)
    print("TEST 1: Quick Pattern Matching (Rule-Based)")
    print("=" * 70)
    
    # Test quick patterns only
    quick_tests = {
        'greeting': ['hi', 'hello', 'hey', 'yo', 'sup', "what's up", 'good morning'],
        'thanks': ['thanks', 'thank you', 'thx', 'ty'],
        'goodbye': ['bye', 'goodbye', 'see you', 'later'],
        'chitchat': ['ok', 'okay', 'cool', 'yes', 'no', 'who are you'],
    }
    
    passed = 0
    total = 0
    
    for expected_type, queries in quick_tests.items():
        print(f"\n--- {expected_type.upper()} ---")
        for query in queries:
            total += 1
            result = quick_pattern_match(query)
            
            if result:
                detected_type, confidence = result
                is_correct = detected_type == expected_type
            else:
                detected_type = "None (needs LLM)"
                confidence = 0
                is_correct = False
            
            if is_correct:
                passed += 1
                status = "✓"
            else:
                status = "✗"
            
            print(f"  {status} '{query}' -> {detected_type} ({confidence:.2f})")
    
    print(f"\n→ Quick Pattern Results: {passed}/{total} ({100*passed/total:.1f}%)")
    return passed, total


def test_llm_classification():
    """Test LLM-based classification."""
    print("\n" + "=" * 70)
    print("TEST 2: LLM-Based Classification")
    print("=" * 70)
    
    # Initialize LLM client
    try:
        from src.llm.llm_client import LLMClient
        llm_client = LLMClient()
        router = LLMQueryRouter(llm_client=llm_client, use_llm=True)
        print("✓ LLM client initialized")
    except Exception as e:
        print(f"✗ LLM client failed: {e}")
        print("  Skipping LLM tests...")
        return 0, 0
    
    passed = 0
    total = 0
    timings = []
    
    for expected_type, queries in TEST_CASES.items():
        print(f"\n--- {expected_type.upper()} ---")
        
        for query in queries:
            total += 1
            start = time.time()
            result = router.classify(query)
            elapsed = (time.time() - start) * 1000  # ms
            timings.append(elapsed)
            
            detected_type = result['query_type']
            confidence = result['confidence']
            method = result.get('method', 'unknown')
            
            is_correct = detected_type == expected_type
            if is_correct:
                passed += 1
                status = "✓"
            else:
                status = "✗"
            
            print(f"  {status} '{query}' -> {detected_type} ({confidence:.2f}) [{method}] {elapsed:.0f}ms")
    
    avg_time = sum(timings) / len(timings) if timings else 0
    print(f"\n→ LLM Classification Results: {passed}/{total} ({100*passed/total:.1f}%)")
    print(f"→ Average latency: {avg_time:.0f}ms")
    
    return passed, total


def interactive_mode():
    """Interactive mode to test custom queries."""
    print("\n" + "=" * 70)
    print("INTERACTIVE MODE - Test your own queries")
    print("Type 'quit' to exit")
    print("=" * 70)
    
    # Initialize
    try:
        from src.llm.llm_client import LLMClient
        llm_client = LLMClient()
        router = LLMQueryRouter(llm_client=llm_client, use_llm=True)
        print("✓ LLM router ready\n")
    except Exception as e:
        print(f"✗ LLM unavailable: {e}")
        router = LLMQueryRouter(llm_client=None, use_llm=False)
        print("→ Using fallback mode\n")
    
    while True:
        try:
            query = input("You: ").strip()
            if query.lower() in ['quit', 'exit', 'q']:
                break
            if not query:
                continue
            
            start = time.time()
            result = router.classify(query)
            elapsed = (time.time() - start) * 1000
            
            print(f"Type: {result['query_type']} (confidence: {result['confidence']:.2f})")
            print(f"Method: {result.get('method', 'unknown')} | Time: {elapsed:.0f}ms")
            if result.get('reasoning'):
                print(f"Reason: {result['reasoning']}")
            print()
            
        except KeyboardInterrupt:
            break
    
    print("\nGoodbye!")


if __name__ == "__main__":
    # Test 1: Quick pattern matching
    quick_passed, quick_total = test_quick_pattern_matching()
    
    # Test 2: LLM classification
    llm_passed, llm_total = test_llm_classification()
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    if quick_total > 0:
        print(f"Quick Pattern Matching: {quick_passed}/{quick_total} ({100*quick_passed/quick_total:.1f}%)")
    if llm_total > 0:
        print(f"LLM Classification: {llm_passed}/{llm_total} ({100*llm_passed/llm_total:.1f}%)")
    
    # Interactive mode prompt
    print("\n")
    response = input("Run interactive mode? (y/n): ").strip().lower()
    if response in ['y', 'yes']:
        interactive_mode()
