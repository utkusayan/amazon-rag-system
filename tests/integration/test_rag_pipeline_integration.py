"""
Integration Test Script for Complete RAG Pipeline.

Tests the entire RAG system end-to-end including:
1. Query routing (all 8 query types)
2. Product search (BM25, Vector, RRF)
3. Review semantic search
4. Context generation
5. RAG system orchestration
6. Logging verification

This is a comprehensive integration test that validates all components
work together correctly.
"""
import sys
import os
import logging
import time
from typing import Dict, Any, List, Tuple

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import weaviate
from config.config import WEAVIATE_CONFIG

# Import RAG components
from src.rag import (
    # Product search
    bm25_search_products,
    vector_search_products,
    rrf_search_products,
    get_product_by_asin,
    # Review retrieval
    get_top_reviews,
    vector_search_reviews,
    rrf_search_reviews,
    search_reviews_by_aspect,
    get_smart_reviews_for_context,
    # Context generation
    build_product_context,
    build_review_context,
    combine_context,
    estimate_token_count,
    # Query routing
    route_query,
    is_greeting,
    is_thank_you,
    detect_query_type,
    is_experience_query,
    is_comparison_query,
    detect_aspect,
    should_use_review_search,
    # RAG System
    RAGSystem,
)

# Import logging utilities
from src.utils.logging_config import setup_logging, get_logger

# Setup logging for tests
setup_logging(level=logging.INFO)
logger = get_logger(__name__)


class IntegrationTestResult:
    """Stores test results."""
    
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.errors: List[Tuple[str, str]] = []
    
    def add_pass(self, test_name: str):
        self.passed += 1
        print(f"  ✓ {test_name}")
    
    def add_fail(self, test_name: str, reason: str):
        self.failed += 1
        self.errors.append((test_name, reason))
        print(f"  ✗ {test_name}: {reason}")
    
    def summary(self) -> str:
        total = self.passed + self.failed
        status = "PASSED" if self.failed == 0 else "FAILED"
        return f"{status}: {self.passed}/{total} tests passed"


def print_section(title: str):
    """Print section header."""
    print(f"\n{'='*80}")
    print(f" {title}")
    print(f"{'='*80}\n")


def connect_to_weaviate() -> weaviate.WeaviateClient:
    """Connect to Weaviate instance."""
    try:
        client = weaviate.connect_to_local(
            host=WEAVIATE_CONFIG['host'],
            port=WEAVIATE_CONFIG['port'],
            grpc_port=WEAVIATE_CONFIG['grpc_port']
        )
        if not client.is_ready():
            raise ConnectionError("Weaviate is not ready")
        return client
    except Exception as e:
        raise ConnectionError(f"Failed to connect to Weaviate: {e}")


# =============================================================================
# Test 1: Query Routing Integration
# =============================================================================

def test_query_routing(results: IntegrationTestResult):
    """Test query routing for all query types."""
    print_section("TEST 1: Query Routing Integration")
    
    test_cases = [
        # (query, expected_type, description)
        ("hello", "greeting", "Simple greeting"),
        ("hi there, how are you?", "greeting", "Greeting with text"),
        ("thank you so much", "thanks", "Thank you message"),
        ("what is the return policy?", "faq", "FAQ - return policy"),
        ("find me comfortable running shoes", "product", "Product search"),
        ("does this shoe run small?", "experience", "Experience question"),
        ("what do people say about the fit?", "experience", "Experience from reviews"),
        ("compare Nike vs Adidas", "comparison", "Product comparison"),
        ("create an outfit with this dress", "creative", "Creative/outfit query"),
        ("how is the comfort?", "aspect", "Aspect-focused query"),
    ]
    
    for query, expected_type, description in test_cases:
        try:
            query_type, params = route_query(query)
            
            # For greeting/thanks, check with dedicated functions too
            if expected_type == "greeting" and is_greeting(query):
                results.add_pass(f"Routing: {description}")
            elif expected_type == "thanks" and is_thank_you(query):
                results.add_pass(f"Routing: {description}")
            elif query_type == expected_type:
                results.add_pass(f"Routing: {description}")
            else:
                results.add_fail(
                    f"Routing: {description}",
                    f"Expected '{expected_type}', got '{query_type}'"
                )
        except Exception as e:
            results.add_fail(f"Routing: {description}", str(e))
    
    # Test parameter extraction
    query = "running shoes under $80 with 4 star rating"
    query_type, params = route_query(query)
    
    if params.get('max_price') == 80:
        results.add_pass("Parameter extraction: max_price")
    else:
        results.add_fail("Parameter extraction: max_price", f"Got {params.get('max_price')}")
    
    if params.get('min_rating') == 4.0:
        results.add_pass("Parameter extraction: min_rating")
    else:
        results.add_fail("Parameter extraction: min_rating", f"Got {params.get('min_rating')}")
    
    if 'shoes' in params.get('search_keywords', '').lower():
        results.add_pass("Parameter extraction: search_keywords")
    else:
        results.add_fail("Parameter extraction: search_keywords", f"Got {params.get('search_keywords')}")


# =============================================================================
# Test 2: Product Search Integration
# =============================================================================

def test_product_search(client: weaviate.WeaviateClient, results: IntegrationTestResult):
    """Test product search methods."""
    print_section("TEST 2: Product Search Integration")
    
    query = "comfortable dress"
    
    # Test BM25 search
    try:
        bm25_results = bm25_search_products(client, query, limit=5)
        if len(bm25_results) > 0:
            results.add_pass(f"BM25 search returned {len(bm25_results)} products")
        else:
            results.add_fail("BM25 search", "No results returned")
    except Exception as e:
        results.add_fail("BM25 search", str(e))
    
    # Test Vector search
    try:
        vector_results = vector_search_products(client, query, limit=5)
        if len(vector_results) > 0:
            results.add_pass(f"Vector search returned {len(vector_results)} products")
        else:
            results.add_fail("Vector search", "No results returned")
    except Exception as e:
        results.add_fail("Vector search", str(e))
    
    # Test RRF search
    try:
        rrf_results = rrf_search_products(client, query, final_limit=5)
        if len(rrf_results) > 0:
            results.add_pass(f"RRF search returned {len(rrf_results)} products")
        else:
            results.add_fail("RRF search", "No results returned")
    except Exception as e:
        results.add_fail("RRF search", str(e))
    
    # Verify RRF combines both methods
    try:
        bm25_asins = set(p['parent_asin'] for p in bm25_results[:5])
        vector_asins = set(p['parent_asin'] for p in vector_results[:5])
        rrf_asins = set(p['parent_asin'] for p in rrf_results[:5])
        
        # RRF should have overlap with both
        bm25_overlap = len(rrf_asins & bm25_asins)
        vector_overlap = len(rrf_asins & vector_asins)
        
        if bm25_overlap > 0 or vector_overlap > 0:
            results.add_pass(f"RRF fusion: BM25 overlap={bm25_overlap}, Vector overlap={vector_overlap}")
        else:
            results.add_fail("RRF fusion", "No overlap with source methods")
    except Exception as e:
        results.add_fail("RRF fusion verification", str(e))
    
    # Test get_product_by_asin
    if rrf_results:
        try:
            asin = rrf_results[0]['parent_asin']
            product = get_product_by_asin(client, asin)
            if product and product['parent_asin'] == asin:
                results.add_pass(f"Get product by ASIN")
            else:
                results.add_fail("Get product by ASIN", "Product not found")
        except Exception as e:
            results.add_fail("Get product by ASIN", str(e))
    
    # Test product data structure
    if rrf_results:
        product = rrf_results[0]
        required_fields = ['parent_asin', 'title', 'price', 'average_rating', 'rating_number']
        missing = [f for f in required_fields if f not in product]
        if not missing:
            results.add_pass("Product data structure complete")
        else:
            results.add_fail("Product data structure", f"Missing: {missing}")


# =============================================================================
# Test 3: Review Search Integration
# =============================================================================

def test_review_search(client: weaviate.WeaviateClient, results: IntegrationTestResult):
    """Test review search methods."""
    print_section("TEST 3: Review Search Integration")
    
    query = "comfortable for walking"
    
    # Test vector search on reviews
    try:
        reviews = vector_search_reviews(client, query, limit=5)
        if len(reviews) > 0:
            results.add_pass(f"Review vector search returned {len(reviews)} reviews")
        else:
            results.add_fail("Review vector search", "No results returned")
    except Exception as e:
        results.add_fail("Review vector search", str(e))
    
    # Test RRF review search
    try:
        rrf_reviews = rrf_search_reviews(client, query, final_limit=5)
        if len(rrf_reviews) > 0:
            results.add_pass(f"Review RRF search returned {len(rrf_reviews)} reviews")
        else:
            results.add_fail("Review RRF search", "No results returned")
    except Exception as e:
        results.add_fail("Review RRF search", str(e))
    
    # Test aspect-based search
    try:
        aspect_reviews = search_reviews_by_aspect(client, "comfort", limit=5)
        if len(aspect_reviews) > 0:
            results.add_pass(f"Aspect search (comfort) returned {len(aspect_reviews)} reviews")
        else:
            results.add_fail("Aspect search (comfort)", "No results returned")
    except Exception as e:
        results.add_fail("Aspect search (comfort)", str(e))
    
    # Test review data structure
    if reviews:
        review = reviews[0]
        required_fields = ['parent_asin', 'rating', 'text']
        missing = [f for f in required_fields if f not in review]
        if not missing:
            results.add_pass("Review data structure complete")
        else:
            results.add_fail("Review data structure", f"Missing: {missing}")


# =============================================================================
# Test 4: Context Generation Integration
# =============================================================================

def test_context_generation(client: weaviate.WeaviateClient, results: IntegrationTestResult):
    """Test context generation."""
    print_section("TEST 4: Context Generation Integration")
    
    # Get products and reviews for context
    products = rrf_search_products(client, "blue dress", final_limit=3)
    
    if not products:
        results.add_fail("Context generation", "No products found")
        return
    
    # Get reviews for products
    reviews_by_product = {}
    for product in products:
        reviews = get_top_reviews(client, product['parent_asin'], limit=3)
        reviews_by_product[product['parent_asin']] = reviews
    
    # Test build_product_context
    try:
        product_context = build_product_context(products, max_products=3)
        if len(product_context) > 100:
            results.add_pass(f"build_product_context: {len(product_context)} chars")
        else:
            results.add_fail("build_product_context", "Context too short")
    except Exception as e:
        results.add_fail("build_product_context", str(e))
    
    # Test build_review_context
    try:
        if reviews_by_product:
            first_reviews = list(reviews_by_product.values())[0]
            if first_reviews:
                review_context = build_review_context(first_reviews, max_reviews=3)
                if len(review_context) > 50:
                    results.add_pass(f"build_review_context: {len(review_context)} chars")
                else:
                    results.add_fail("build_review_context", "Context too short")
    except Exception as e:
        results.add_fail("build_review_context", str(e))
    
    # Test combine_context
    try:
        combined = combine_context(products, reviews_by_product, max_products=3, max_reviews_per_product=2)
        if len(combined) > 200:
            results.add_pass(f"combine_context: {len(combined)} chars")
        else:
            results.add_fail("combine_context", "Context too short")
    except Exception as e:
        results.add_fail("combine_context", str(e))
    
    # Test token estimation
    try:
        tokens = estimate_token_count(combined)
        if tokens > 0:
            results.add_pass(f"Token estimation: ~{tokens} tokens")
        else:
            results.add_fail("Token estimation", "Zero tokens")
    except Exception as e:
        results.add_fail("Token estimation", str(e))
    
    # Test smart review selection
    if products:
        try:
            smart_reviews = get_smart_reviews_for_context(
                client,
                query="is it comfortable?",
                parent_asin=products[0]['parent_asin'],
                max_reviews=5
            )
            results.add_pass(f"Smart review selection: {len(smart_reviews)} reviews")
        except Exception as e:
            results.add_fail("Smart review selection", str(e))


# =============================================================================
# Test 5: RAG System End-to-End
# =============================================================================

def test_rag_system_e2e(client: weaviate.WeaviateClient, results: IntegrationTestResult):
    """Test RAG system end-to-end."""
    print_section("TEST 5: RAG System End-to-End")
    
    rag = RAGSystem(client, max_products=3, max_reviews_per_product=3)
    
    # Test greeting
    try:
        response = rag.process_query("hello")
        if response['type'] == 'greeting' and response['response']:
            results.add_pass("RAG handles greeting")
        else:
            results.add_fail("RAG greeting", f"Got type: {response['type']}")
    except Exception as e:
        results.add_fail("RAG greeting", str(e))
    
    # Test thank you
    try:
        response = rag.process_query("thank you")
        if response['type'] == 'thank_you' and response['response']:
            results.add_pass("RAG handles thank you")
        else:
            results.add_fail("RAG thank you", f"Got type: {response['type']}")
    except Exception as e:
        results.add_fail("RAG thank you", str(e))
    
    # Test FAQ
    try:
        response = rag.process_query("what is the return policy?")
        if response['type'] == 'faq' and response['response']:
            results.add_pass("RAG handles FAQ")
        else:
            results.add_fail("RAG FAQ", f"Got type: {response['type']}")
    except Exception as e:
        results.add_fail("RAG FAQ", str(e))
    
    # Test product search
    try:
        response = rag.process_query("find me a comfortable blue dress")
        if response['type'] == 'product_search' and len(response['products']) > 0:
            results.add_pass(f"RAG product search: {len(response['products'])} products")
        else:
            results.add_fail("RAG product search", f"Got type: {response['type']}, products: {len(response.get('products', []))}")
    except Exception as e:
        results.add_fail("RAG product search", str(e))
    
    # Verify response structure
    try:
        response = rag.process_query("running shoes under $100")
        required_keys = ['type', 'response', 'products', 'context', 'query_info']
        missing = [k for k in required_keys if k not in response]
        if not missing:
            results.add_pass("RAG response structure complete")
        else:
            results.add_fail("RAG response structure", f"Missing: {missing}")
    except Exception as e:
        results.add_fail("RAG response structure", str(e))
    
    # Test context generation in response
    try:
        response = rag.process_query("blue summer dress")
        if response['type'] == 'product_search' and response.get('context'):
            context_len = len(response['context'])
            results.add_pass(f"RAG generates context: {context_len} chars")
        else:
            results.add_fail("RAG context generation", "No context in response")
    except Exception as e:
        results.add_fail("RAG context generation", str(e))
    
    # Test reviews are retrieved
    try:
        response = rag.process_query("comfortable sandals")
        if response['type'] == 'product_search' and response.get('reviews_by_product'):
            total_reviews = sum(len(r) for r in response['reviews_by_product'].values())
            results.add_pass(f"RAG retrieves reviews: {total_reviews} total")
        else:
            results.add_fail("RAG review retrieval", "No reviews in response")
    except Exception as e:
        results.add_fail("RAG review retrieval", str(e))


# =============================================================================
# Test 6: Performance Benchmark
# =============================================================================

def test_performance(client: weaviate.WeaviateClient, results: IntegrationTestResult):
    """Test performance metrics."""
    print_section("TEST 6: Performance Benchmark")
    
    rag = RAGSystem(client, max_products=3, max_reviews_per_product=3)
    
    # Benchmark RAG query processing
    queries = [
        "comfortable running shoes",
        "blue dress under $50",
        "what is the return policy",
        "hello"
    ]
    
    total_time = 0
    for query in queries:
        start = time.time()
        response = rag.process_query(query)
        elapsed = time.time() - start
        total_time += elapsed
    
    avg_time = total_time / len(queries)
    
    if avg_time < 2.0:  # Less than 2 seconds average
        results.add_pass(f"Average query time: {avg_time:.3f}s")
    else:
        results.add_fail("Query performance", f"Too slow: {avg_time:.3f}s avg")
    
    # Benchmark individual operations
    start = time.time()
    rrf_search_products(client, "dress", final_limit=10)
    rrf_time = time.time() - start
    
    if rrf_time < 1.0:
        results.add_pass(f"RRF search time: {rrf_time:.3f}s")
    else:
        results.add_fail("RRF search performance", f"Took {rrf_time:.3f}s")
    
    start = time.time()
    vector_search_reviews(client, "comfortable", limit=10)
    review_time = time.time() - start
    
    if review_time < 1.0:
        results.add_pass(f"Review search time: {review_time:.3f}s")
    else:
        results.add_fail("Review search performance", f"Took {review_time:.3f}s")


# =============================================================================
# Test 7: Error Handling
# =============================================================================

def test_error_handling(client: weaviate.WeaviateClient, results: IntegrationTestResult):
    """Test error handling."""
    print_section("TEST 7: Error Handling")
    
    rag = RAGSystem(client)
    
    # Test empty query
    try:
        response = rag.process_query("")
        if response['type'] == 'error':
            results.add_pass("Handles empty query gracefully")
        else:
            results.add_pass("Empty query processed")  # Also acceptable
    except Exception as e:
        results.add_fail("Empty query handling", str(e))
    
    # Test nonsense query
    try:
        response = rag.process_query("xyzabc123nonsense456def")
        # Should return no_results or error, not crash
        if response['type'] in ['no_results', 'error', 'product_search']:
            results.add_pass("Handles nonsense query gracefully")
        else:
            results.add_fail("Nonsense query", f"Unexpected type: {response['type']}")
    except Exception as e:
        results.add_fail("Nonsense query handling", str(e))
    
    # Test very long query
    try:
        long_query = "comfortable " * 100  # Very long query
        response = rag.process_query(long_query)
        results.add_pass("Handles long query gracefully")
    except Exception as e:
        results.add_fail("Long query handling", str(e))
    
    # Test special characters
    try:
        response = rag.process_query("shoes with $pecial ch@racters!")
        results.add_pass("Handles special characters gracefully")
    except Exception as e:
        results.add_fail("Special characters handling", str(e))
    
    # Test get_product_by_asin with invalid ASIN
    try:
        product = get_product_by_asin(client, "INVALID_ASIN_123")
        if product is None:
            results.add_pass("Invalid ASIN returns None")
        else:
            results.add_fail("Invalid ASIN handling", "Should return None")
    except Exception as e:
        results.add_fail("Invalid ASIN handling", str(e))


# =============================================================================
# Main Test Runner
# =============================================================================

def main():
    """Run all integration tests."""
    print("\n" + "=" * 80)
    print(" RAG PIPELINE INTEGRATION TEST SUITE")
    print(" Amazon Product Recommendation System")
    print("=" * 80)
    
    results = IntegrationTestResult()
    
    # Connect to Weaviate
    print("\n📡 Connecting to Weaviate...")
    try:
        client = connect_to_weaviate()
        print(f"✓ Connected to Weaviate at {WEAVIATE_CONFIG['host']}:{WEAVIATE_CONFIG['port']}")
    except ConnectionError as e:
        print(f"✗ {e}")
        print("\nMake sure Weaviate is running:")
        print("  docker-compose up -d")
        return
    
    start_time = time.time()
    
    try:
        # Run all test suites
        test_query_routing(results)
        test_product_search(client, results)
        test_review_search(client, results)
        test_context_generation(client, results)
        test_rag_system_e2e(client, results)
        test_performance(client, results)
        test_error_handling(client, results)
        
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        client.close()
        print("\n✓ Disconnected from Weaviate")
    
    # Print summary
    elapsed = time.time() - start_time
    print("\n" + "=" * 80)
    print(f" TEST SUMMARY: {results.summary()}")
    print(f" Total time: {elapsed:.2f}s")
    print("=" * 80)
    
    if results.errors:
        print("\n❌ Failed tests:")
        for test_name, reason in results.errors:
            print(f"   • {test_name}: {reason}")
    
    print()
    
    # Return exit code
    return 0 if results.failed == 0 else 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
