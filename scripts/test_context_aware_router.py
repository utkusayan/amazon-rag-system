#!/usr/bin/env python3
"""
Test script for Context-Aware Query Classification.

Tests that the LLM router correctly understands follow-up queries
by using conversation history to resolve context.

Run with: python scripts/test_context_aware_router.py
"""
import sys
import os
import time

# Add project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load .env - handle missing dotenv
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # Manual .env loading
    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env')
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                if '=' in line and not line.startswith('#'):
                    key, value = line.strip().split('=', 1)
                    os.environ[key] = value

from src.rag.query_router_llm import (
    LLMQueryRouter, 
    classify_query_with_context,
    quick_pattern_match
)
from src.llm.llm_client import LLMClient


def test_context_aware_classification():
    """Test context-aware query classification."""
    print("=" * 70)
    print("CONTEXT-AWARE QUERY CLASSIFICATION TEST")
    print("=" * 70)
    
    # Initialize
    try:
        llm_client = LLMClient()
        router = LLMQueryRouter(llm_client=llm_client, use_llm=True)
        print("✓ LLM router initialized\n")
    except Exception as e:
        print(f"✗ Failed to initialize: {e}")
        return
    
    # Simulate a conversation
    conversation = []
    
    # Test scenarios
    test_scenarios = [
        {
            'turn': 1,
            'query': "Find Nike running shoes under $80",
            'expected_type': 'product',
            'expected_refers_to_previous': False,
        },
        {
            'turn': 2,
            'query': "What about Adidas?",
            'expected_type': 'follow_up',
            'expected_refers_to_previous': True,
            'expected_resolved_contains': ['adidas', 'running', 'shoes'],  # Should include context
        },
        {
            'turn': 3,
            'query': "Are they comfortable?",
            'expected_type': 'experience',
            'expected_refers_to_previous': True,
        },
        {
            'turn': 4,
            'query': "Show me cheaper ones",
            'expected_type': 'follow_up',
            'expected_refers_to_previous': True,
        },
        {
            'turn': 5,
            'query': "Thanks!",
            'expected_type': 'thanks',
            'expected_refers_to_previous': False,
        },
    ]
    
    passed = 0
    total = len(test_scenarios)
    
    for scenario in test_scenarios:
        turn = scenario['turn']
        query = scenario['query']
        expected_type = scenario['expected_type']
        expected_refers = scenario.get('expected_refers_to_previous', False)
        
        print(f"\n--- Turn {turn} ---")
        print(f"Query: \"{query}\"")
        print(f"History: {len(conversation)} previous turns")
        
        # Classify with context
        start = time.time()
        result = router.classify(query, conversation_history=conversation)
        elapsed = (time.time() - start) * 1000
        
        # Check results
        actual_type = result['query_type']
        actual_refers = result.get('refers_to_previous', False)
        resolved = result.get('resolved_query', query)
        
        # Determine if test passed
        type_ok = actual_type == expected_type
        refers_ok = actual_refers == expected_refers
        
        # Check resolved query contains expected terms (if specified)
        resolved_ok = True
        if 'expected_resolved_contains' in scenario and actual_refers:
            resolved_lower = resolved.lower()
            for term in scenario['expected_resolved_contains']:
                if term.lower() not in resolved_lower:
                    resolved_ok = False
                    break
        
        test_passed = type_ok and refers_ok and resolved_ok
        if test_passed:
            passed += 1
            status = "✓ PASS"
        else:
            status = "✗ FAIL"
        
        print(f"Result: {actual_type} (confidence: {result['confidence']:.2f})")
        print(f"Refers to previous: {actual_refers}")
        if actual_refers:
            print(f"Resolved query: \"{resolved}\"")
        if result.get('continuation_context'):
            print(f"Context: {result['continuation_context']}")
        print(f"Time: {elapsed:.0f}ms | Method: {result.get('method', 'unknown')}")
        print(f"{status}")
        
        if not test_passed:
            print(f"  Expected: type={expected_type}, refers={expected_refers}")
            print(f"  Got: type={actual_type}, refers={actual_refers}")
        
        # Add to conversation history for next turn
        conversation.append({"role": "user", "content": query})
        # Simulate assistant response
        conversation.append({"role": "assistant", "content": f"[Response to: {query}]"})
    
    # Summary
    print("\n" + "=" * 70)
    print(f"RESULTS: {passed}/{total} tests passed ({100*passed/total:.1f}%)")
    print("=" * 70)
    
    return passed == total


def test_without_context():
    """Test that same queries behave differently without context."""
    print("\n" + "=" * 70)
    print("COMPARISON: Same Queries WITHOUT Context")
    print("=" * 70)
    
    try:
        llm_client = LLMClient()
        router = LLMQueryRouter(llm_client=llm_client, use_llm=True)
    except Exception as e:
        print(f"✗ Failed: {e}")
        return
    
    queries = [
        "What about Adidas?",
        "Are they comfortable?",
        "Show me cheaper ones",
    ]
    
    for query in queries:
        # Without history
        result_no_ctx = router.classify(query, conversation_history=None)
        
        # With history
        history = [
            {"role": "user", "content": "Find Nike running shoes under $80"},
            {"role": "assistant", "content": "Here are some Nike running shoes..."}
        ]
        result_with_ctx = router.classify(query, conversation_history=history)
        
        print(f"\nQuery: \"{query}\"")
        print(f"  Without context: {result_no_ctx['query_type']} (refers_prev: {result_no_ctx.get('refers_to_previous', False)})")
        print(f"  With context:    {result_with_ctx['query_type']} (refers_prev: {result_with_ctx.get('refers_to_previous', False)})")
        if result_with_ctx.get('resolved_query') != query:
            print(f"  Resolved to:     \"{result_with_ctx.get('resolved_query')}\"")


if __name__ == "__main__":
    # Test 1: Context-aware classification
    success = test_context_aware_classification()
    
    # Test 2: Comparison with/without context
    test_without_context()
    
    print("\n" + "=" * 70)
    print("TESTS COMPLETE")
    print("=" * 70)
