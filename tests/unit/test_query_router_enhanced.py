"""
Test script for Enhanced Query Router.
Tests detection of experience queries (including aspect detection), comparisons, etc.
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.rag.query_router import (
    detect_query_type,
    is_experience_query,
    is_comparison_query,
    is_creative_query,
    detect_aspect,
    parse_query,
    get_query_intent,
    extract_comparison_items,
    get_review_search_query,
    classify_query_complexity,
    should_use_review_search,
    ASPECT_KEYWORDS
)


def print_section(title: str):
    """Print section header."""
    print(f"\n{'='*80}")
    print(f" {title}")
    print(f"{'='*80}\n")


def test_query_type_detection():
    """Test basic query type detection."""
    print_section("TEST 1: Query Type Detection")
    
    test_cases = [
        # (query, expected_type)
        ("hello", "greeting"),
        ("hi there", "greeting"),
        ("thanks for your help", "thanks"),
        ("what is your return policy?", "faq"),
        ("how do I track my order?", "faq"),
        ("find me running shoes under $50", "product"),
        ("show me blue dresses", "product"),
        ("is this shoe comfortable?", "experience"),
        ("does it run small?", "experience"),
        ("what do people say about the fit?", "experience"),
        ("how is the durability?", "experience"),
        ("comfortable shoes for walking", "experience"),
        ("nike vs adidas running shoes", "comparison"),
        ("which is better, leather or canvas?", "comparison"),
        ("create an outfit for a beach party", "creative"),
        ("what should I wear with this dress?", "creative"),
    ]
    
    passed = 0
    failed = 0
    
    for query, expected in test_cases:
        result = detect_query_type(query)
        status = "✓" if result == expected else "✗"
        if result == expected:
            passed += 1
        else:
            failed += 1
        print(f"{status} '{query[:50]}'")
        print(f"   Expected: {expected}, Got: {result}")
        print()
    
    print(f"\nResults: {passed} passed, {failed} failed")


def test_experience_query_detection():
    """Test experience-based query detection."""
    print_section("TEST 2: Experience Query Detection")
    
    positive_cases = [
        "is it comfortable?",
        "does it run small?",
        "is this true to size?",
        "how is the quality?",
        "what do people say about it?",
        "has anyone tried this?",
        "is it worth the money?",
        "does it hold up well?",
        "does it last long?",
        "what's the real experience with this product?",
        "based on reviews, is it good?",
    ]
    
    negative_cases = [
        "find comfortable shoes",
        "show me running shoes",
        "I want to buy sneakers",
        "blue dress under $50",
    ]
    
    print("Positive cases (should be True):")
    for query in positive_cases:
        result = is_experience_query(query)
        status = "✓" if result else "✗"
        print(f"  {status} '{query}' -> {result}")
    
    print("\nNegative cases (should be False):")
    for query in negative_cases:
        result = is_experience_query(query)
        status = "✓" if not result else "✗"
        print(f"  {status} '{query}' -> {result}")


def test_aspect_detection():
    """Test aspect detection in queries."""
    print_section("TEST 3: Aspect Detection")
    
    test_cases = [
        ("is it comfortable for walking?", "comfort"),
        ("does it fit true to size?", "fit"),
        ("how durable is the material?", "durability"),
        ("is it stylish?", "style"),
        ("is it worth the price?", "value"),
        ("what is the material like?", "material"),
        ("does the color match the picture?", "color"),
        ("is it waterproof?", "waterproof"),
        ("is it warm enough for winter?", "warmth"),
        ("show me running shoes", None),  # No specific aspect
    ]
    
    for query, expected in test_cases:
        result = detect_aspect(query)
        status = "✓" if result == expected else "✗"
        print(f"{status} '{query}'")
        print(f"   Expected: {expected}, Got: {result}")


def test_comparison_detection():
    """Test comparison query detection."""
    print_section("TEST 4: Comparison Query Detection")
    
    test_cases = [
        ("nike vs adidas", True, ["nike", "adidas"]),
        ("compare leather and canvas shoes", True, ["leather", "canvas shoes"]),
        ("which is better, sneakers or boots?", True, []),
        ("should I get the red or blue one?", True, ["red", "blue one"]),
        ("find me running shoes", False, []),
        ("comfortable walking shoes", False, []),
    ]
    
    for query, expected_is_comparison, expected_items in test_cases:
        is_comp = is_comparison_query(query)
        items = extract_comparison_items(query) if is_comp else []
        
        status = "✓" if is_comp == expected_is_comparison else "✗"
        print(f"{status} '{query}'")
        print(f"   Is comparison: {is_comp}")
        if items:
            print(f"   Items: {items}")


def test_creative_detection():
    """Test creative/outfit query detection."""
    print_section("TEST 5: Creative Query Detection")
    
    positive_cases = [
        "create an outfit for a wedding",
        "what should I wear with this dress?",
        "help me put together a casual look",
        "suggest something to pair with these shoes",
        "coordinate an outfit for work",
    ]
    
    negative_cases = [
        "find me a dress",
        "show me blue shoes",
        "is this comfortable?",
    ]
    
    print("Positive cases (should be True):")
    for query in positive_cases:
        result = is_creative_query(query)
        status = "✓" if result else "✗"
        print(f"  {status} '{query}' -> {result}")
    
    print("\nNegative cases (should be False):")
    for query in negative_cases:
        result = is_creative_query(query)
        status = "✓" if not result else "✗"
        print(f"  {status} '{query}' -> {result}")


def test_parse_query():
    """Test comprehensive query parsing."""
    print_section("TEST 6: Comprehensive Query Parsing")
    
    test_queries = [
        "find comfortable running shoes under $100 with good ratings",
        "is this shoe comfortable for all day walking?",
        "nike vs adidas for marathon running",
        "create a casual summer outfit",
        "what do customers say about the durability?",
    ]
    
    for query in test_queries:
        print(f"Query: '{query}'")
        print("-" * 60)
        
        result = parse_query(query)
        
        for key, value in result.items():
            if value is not None and value != '' and value != []:
                print(f"  {key}: {value}")
        print()


def test_query_intent():
    """Test query intent analysis."""
    print_section("TEST 7: Query Intent Analysis")
    
    test_queries = [
        "is it true to size?",
        "find waterproof hiking boots under $150",
        "compare nike and adidas running shoes",
        "what outfit goes with black heels?",
    ]
    
    for query in test_queries:
        print(f"Query: '{query}'")
        print("-" * 60)
        
        intent = get_query_intent(query)
        
        for key, value in intent.items():
            if value:  # Only show truthy values
                print(f"  {key}: {value}")
        print()


def test_review_search_query_optimization():
    """Test query optimization for review search."""
    print_section("TEST 8: Review Search Query Optimization")
    
    test_cases = [
        ("is it comfortable?", "comfort"),
        ("does it run small?", "fit"),
        ("is the quality good?", "durability"),
        ("is it worth the money?", "value"),
        ("what's it like in rain?", "waterproof"),
    ]
    
    for query, aspect in test_cases:
        optimized = get_review_search_query(query, aspect)
        print(f"Original: '{query}'")
        print(f"Aspect: {aspect}")
        print(f"Optimized: '{optimized}'")
        print()


def test_query_complexity():
    """Test query complexity classification."""
    print_section("TEST 9: Query Complexity Classification")
    
    test_cases = [
        ("running shoes", "simple"),
        ("comfortable running shoes under $100", "moderate"),
        ("compare nike and adidas running shoes with good arch support under $150 with at least 4 stars", "complex"),
    ]
    
    for query, expected in test_cases:
        result = classify_query_complexity(query)
        status = "✓" if result == expected else "✗"
        print(f"{status} '{query[:60]}...' if len(query) > 60 else '{query}'")
        print(f"   Expected: {expected}, Got: {result}")


def test_should_use_review_search():
    """Test review search decision."""
    print_section("TEST 10: Should Use Review Search")
    
    review_queries = [
        "is it comfortable?",
        "does it run small?",
        "what do people say about quality?",
        "is it durable?",
    ]
    
    product_queries = [
        "find running shoes",
        "show me blue dresses under $50",
        "best rated sneakers",
    ]
    
    print("Review search queries (should be True):")
    for query in review_queries:
        result = should_use_review_search(query)
        status = "✓" if result else "✗"
        print(f"  {status} '{query}' -> {result}")
    
    print("\nProduct search queries (should be False):")
    for query in product_queries:
        result = should_use_review_search(query)
        status = "✓" if not result else "✗"
        print(f"  {status} '{query}' -> {result}")


def main():
    """Run all tests."""
    print("\n" + "="*80)
    print(" ENHANCED QUERY ROUTER TEST SUITE")
    print("="*80)
    
    test_query_type_detection()
    test_experience_query_detection()
    test_aspect_detection()
    test_comparison_detection()
    test_creative_detection()
    test_parse_query()
    test_query_intent()
    test_review_search_query_optimization()
    test_query_complexity()
    test_should_use_review_search()
    
    print("\n" + "="*80)
    print(" ✓ ALL TESTS COMPLETED!")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
