"""
Test script for query router module.
"""
import sys
import os

# Add parent directory to path to import src modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.rag.query_router import (
    detect_query_type,
    extract_price_range,
    extract_rating_threshold,
    extract_search_keywords,
    parse_query,
    route_query,
    is_greeting,
    is_thank_you,
    get_query_intent
)


def test_query_type_detection():
    """Test FAQ vs product query detection."""
    print("=" * 60)
    print("Test 1: Query Type Detection")
    print("=" * 60)
    
    test_cases = [
        ("find blue dress", "product"),
        ("what is the return policy", "faq"),
        ("running shoes under $50", "product"),
        ("how do I track my order", "faq"),
        ("need wireless headphones", "product"),
        ("when will my order arrive", "faq"),
        ("comfortable sneakers", "product"),
    ]
    
    for query, expected in test_cases:
        result = detect_query_type(query)
        status = "✓" if result == expected else "✗"
        print(f"{status} Query: '{query}'")
        print(f"  Expected: {expected}, Got: {result}")
    print()


def test_price_extraction():
    """Test price range extraction."""
    print("=" * 60)
    print("Test 2: Price Range Extraction")
    print("=" * 60)
    
    test_cases = [
        ("dress under $50", (None, 50.0)),
        ("jacket between $20 and $50", (20.0, 50.0)),
        ("shoes $30-$80", (30.0, 80.0)),
        ("headphones under 100", (None, 100.0)),
        ("laptop over $500", (500.0, None)),
        ("tablet", (None, None)),
    ]
    
    for query, expected in test_cases:
        result = extract_price_range(query)
        status = "✓" if result == expected else "✗"
        print(f"{status} Query: '{query}'")
        print(f"  Expected: {expected}, Got: {result}")
    print()


def test_rating_extraction():
    """Test rating threshold extraction."""
    print("=" * 60)
    print("Test 3: Rating Threshold Extraction")
    print("=" * 60)
    
    test_cases = [
        ("shoes with 4+ stars", 4.0),
        ("highly rated headphones", 4.5),
        ("rating above 4.5", 4.5),
        ("good rating laptop", 4.0),
        ("top rated products", 4.5),
        ("blue dress", None),
    ]
    
    for query, expected in test_cases:
        result = extract_rating_threshold(query)
        status = "✓" if result == expected else "✗"
        print(f"{status} Query: '{query}'")
        print(f"  Expected: {expected}, Got: {result}")
    print()


def test_keyword_extraction():
    """Test search keyword extraction."""
    print("=" * 60)
    print("Test 4: Search Keyword Extraction")
    print("=" * 60)
    
    test_cases = [
        ("find blue dress under $50", "blue dress"),
        ("looking for running shoes with 4+ stars", "running shoes"),
        ("need wireless headphones", "wireless headphones"),
        ("show me jackets between $20 and $50", "jackets"),
        ("highly rated laptops", "laptops"),
    ]
    
    for query, expected in test_cases:
        result = extract_search_keywords(query)
        status = "✓" if result.strip() == expected else "✗"
        print(f"{status} Query: '{query}'")
        print(f"  Expected: '{expected}', Got: '{result}'")
    print()


def test_full_query_parsing():
    """Test complete query parsing."""
    print("=" * 60)
    print("Test 5: Full Query Parsing")
    print("=" * 60)
    
    test_queries = [
        "find blue dress under $50 with 4+ stars",
        "running shoes between $30 and $80 highly rated",
        "what is the return policy",
        "wireless headphones under 100",
        "laptops over $500 with good rating",
    ]
    
    for query in test_queries:
        print(f"Query: '{query}'")
        result = parse_query(query)
        print(f"  Type: {result['query_type']}")
        if result['search_keywords']:
            print(f"  Keywords: {result['search_keywords']}")
        if result['min_price'] is not None or result['max_price'] is not None:
            print(f"  Price: ${result['min_price'] or 0} - ${result['max_price'] or '∞'}")
        if result['min_rating'] is not None:
            print(f"  Min Rating: {result['min_rating']}")
        if result['category']:
            print(f"  Category: {result['category']}")
        print()


def test_route_query():
    """Test query routing."""
    print("=" * 60)
    print("Test 6: Query Routing")
    print("=" * 60)
    
    test_queries = [
        "find comfortable running shoes under $60 with 4.5+ stars",
        "how do I return a product",
        "blue dresses between $20 and $40",
    ]
    
    for query in test_queries:
        query_type, params = route_query(query)
        print(f"Query: '{query}'")
        print(f"  Route: {query_type}")
        print(f"  Parameters: {params}")
        print()


def test_intent_detection():
    """Test greeting and thank you detection."""
    print("=" * 60)
    print("Test 7: Intent Detection")
    print("=" * 60)
    
    test_cases = [
        ("hello", True, False),
        ("hi there", True, False),
        ("thanks for the help", False, True),
        ("find blue dress", False, False),
        ("thank you", False, True),
    ]
    
    for query, is_greet, is_thanks in test_cases:
        greet_result = is_greeting(query)
        thanks_result = is_thank_you(query)
        greet_status = "✓" if greet_result == is_greet else "✗"
        thanks_status = "✓" if thanks_result == is_thanks else "✗"
        print(f"Query: '{query}'")
        print(f"  {greet_status} Greeting: {greet_result} (expected {is_greet})")
        print(f"  {thanks_status} Thank you: {thanks_result} (expected {is_thanks})")
    print()


def test_query_intent():
    """Test comprehensive intent analysis."""
    print("=" * 60)
    print("Test 8: Comprehensive Query Intent")
    print("=" * 60)
    
    test_queries = [
        "hello",
        "find blue dress under $50",
        "thanks for your help",
        "what is the return policy",
    ]
    
    for query in test_queries:
        intent = get_query_intent(query)
        print(f"Query: '{query}'")
        print(f"  Intent: {intent}")
        print()


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("TESTING QUERY ROUTER MODULE")
    print("=" * 60 + "\n")
    
    test_query_type_detection()
    test_price_extraction()
    test_rating_extraction()
    test_keyword_extraction()
    test_full_query_parsing()
    test_route_query()
    test_intent_detection()
    test_query_intent()
    
    print("=" * 60)
    print("ALL TESTS COMPLETED")
    print("=" * 60)
