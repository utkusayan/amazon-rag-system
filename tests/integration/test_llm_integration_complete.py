"""
Comprehensive test suite for complete LLM integration validation.
Tests all components, error handling, and response quality.
"""
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import weaviate
import time
from src.rag.rag_system import RAGSystemWithLLM
from src.llm.llm_client import LLMClient, create_llm_client
from src.llm.prompt_templates import PromptTemplates
from config.config import WEAVIATE_CONFIG, RAG_CONFIG, LLM_CONFIG


class LLMIntegrationTester:
    """Comprehensive test suite for LLM integration."""
    
    def __init__(self):
        self.client = None
        self.rag = None
        self.test_results = {
            'passed': 0,
            'failed': 0,
            'total_tokens': 0,
            'total_cost': 0.0,
            'errors': []
        }
    
    def setup(self):
        """Setup test environment."""
        print("\n" + "="*70)
        print("LLM INTEGRATION - COMPREHENSIVE TEST SUITE")
        print("="*70)
        
        # Check API key
        if not LLM_CONFIG.get('api_key'):
            print("\n❌ CRITICAL: OPENAI_API_KEY not found in environment")
            print("Please set up your .env file with:")
            print("  OPENAI_API_KEY=your_key_here")
            return False
        
        print("\n✓ OpenAI API key found")
        
        # Connect to Weaviate
        print("✓ Connecting to Weaviate...")
        try:
            self.client = weaviate.connect_to_local(
                host=WEAVIATE_CONFIG['host'],
                port=WEAVIATE_CONFIG['port'],
                grpc_port=WEAVIATE_CONFIG['grpc_port']
            )
            print("✓ Connected to Weaviate successfully")
        except Exception as e:
            print(f"❌ Failed to connect to Weaviate: {e}")
            return False
        
        # Initialize RAG system
        print("✓ Initializing RAG system with LLM...")
        try:
            self.rag = RAGSystemWithLLM(
                client=self.client,
                max_products=RAG_CONFIG['max_products'],
                use_llm=True
            )
            print("✓ RAG system initialized with LLM enabled")
        except Exception as e:
            print(f"❌ Failed to initialize RAG: {e}")
            return False
        
        print("\n" + "="*70)
        print("SETUP COMPLETE - Starting Tests")
        print("="*70)
        
        return True
    
    def teardown(self):
        """Cleanup test environment."""
        if self.client:
            self.client.close()
            print("\n✓ Disconnected from Weaviate")
    
    def run_test(self, test_name: str, test_func):
        """Run a single test and track results."""
        print(f"\n{'─'*70}")
        print(f"TEST: {test_name}")
        print(f"{'─'*70}")
        
        try:
            test_func()
            self.test_results['passed'] += 1
            print(f"✅ PASSED: {test_name}")
            return True
        except AssertionError as e:
            self.test_results['failed'] += 1
            self.test_results['errors'].append({
                'test': test_name,
                'error': str(e)
            })
            print(f"❌ FAILED: {test_name}")
            print(f"   Error: {e}")
            return False
        except Exception as e:
            self.test_results['failed'] += 1
            self.test_results['errors'].append({
                'test': test_name,
                'error': str(e)
            })
            print(f"❌ ERROR: {test_name}")
            print(f"   Exception: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def track_tokens(self, response: dict):
        """Track token usage and cost."""
        if response.get('tokens_used'):
            tokens = response['tokens_used']
            self.test_results['total_tokens'] += tokens
            
            # Cost estimation (GPT-3.5-turbo: ~$0.0015 per 1K output tokens)
            cost = (tokens / 1000) * 0.0015
            self.test_results['total_cost'] += cost
    
    # Test 1: Greeting Query
    def test_greeting(self):
        """Test greeting query handling."""
        queries = ["Hello!", "Hi there", "Hey"]
        
        for query in queries:
            print(f"\n  Testing: '{query}'")
            response = self.rag.process_query(query)
            
            assert response['type'] == 'greeting', f"Expected 'greeting', got '{response['type']}'"
            assert len(response['response']) > 0, "Response is empty"
            assert 'hello' in response['response'].lower() or 'hi' in response['response'].lower(), \
                "Response doesn't contain greeting"
            
            self.track_tokens(response)
            print(f"  ✓ Response: {response['response'][:60]}...")
            if response.get('tokens_used'):
                print(f"  ✓ Tokens: {response['tokens_used']}")
    
    # Test 2: FAQ Queries
    def test_faq(self):
        """Test FAQ query handling with LLM."""
        faq_queries = [
            "What is your return policy?",
            "How do I track my order?"
        ]
        
        for query in faq_queries:
            print(f"\n  Testing: '{query}'")
            response = self.rag.process_query(query)
            
            assert response['type'] == 'faq', f"Expected 'faq', got '{response['type']}'"
            assert len(response['response']) > 50, "FAQ response too short"
            
            # Should use LLM with low temperature for factual answers
            if response.get('tokens_used'):
                assert response['tokens_used'] > 0, "No tokens tracked for LLM response"
                print(f"  ✓ Tokens: {response['tokens_used']}")
            
            self.track_tokens(response)
            print(f"  ✓ Response: {response['response'][:80]}...")
    
    # Test 3: Product Search with Natural Language
    def test_product_search_natural(self):
        """Test product search with natural language query."""
        query = "I need a comfortable blue dress for summer under $50"
        
        print(f"\n  Testing: '{query}'")
        response = self.rag.process_query(query)
        
        assert response['type'] == 'product_search', f"Expected 'product_search', got '{response['type']}'"
        assert len(response['response']) > 100, "Product response too short for natural language"
        assert response.get('products'), "No products returned"
        assert len(response['products']) > 0, "Empty product list"
        
        # Check if LLM was used
        if response.get('tokens_used'):
            assert response['tokens_used'] > 100, "Token count too low for product search"
            print(f"  ✓ Tokens: {response['tokens_used']}")
            print(f"  ✓ Model: {response.get('model', 'unknown')}")
        
        self.track_tokens(response)
        
        # Verify product structure
        product = response['products'][0]
        assert 'title' in product, "Product missing title"
        assert 'price' in product, "Product missing price"
        assert 'average_rating' in product, "Product missing rating"
        
        print(f"  ✓ Found {len(response['products'])} products")
        print(f"  ✓ Response: {response['response'][:100]}...")
    
    # Test 4: Creative/Styling Query
    def test_creative_query(self):
        """Test creative styling query with higher temperature."""
        queries = [
            "Create a stylish summer outfit for a beach party",
            "What should I wear for a casual office meeting?",
            "Suggest a fashionable look for a weekend brunch"
        ]
        
        for query in queries:
            print(f"\n  Testing: '{query}'")
            response = self.rag.process_query(query)
            
            # Should be treated as product search but with creative tone
            assert response['type'] == 'product_search', f"Expected 'product_search', got '{response['type']}'"
            assert len(response['response']) > 100, "Creative response too short"
            
            # Creative queries should use more tokens (higher temperature = more verbose)
            if response.get('tokens_used'):
                print(f"  ✓ Tokens: {response['tokens_used']} (creative mode)")
                assert response['tokens_used'] > 50, "Token count too low for creative query"
            
            self.track_tokens(response)
            print(f"  ✓ Response: {response['response'][:100]}...")
    
    # Test 5: Thank You Query
    def test_thank_you(self):
        """Test thank you query handling."""
        queries = ["Thank you!", "Thanks", "I appreciate your help"]
        
        for query in queries:
            print(f"\n  Testing: '{query}'")
            response = self.rag.process_query(query)
            
            assert response['type'] == 'thank_you', f"Expected 'thank_you', got '{response['type']}'"
            assert len(response['response']) > 0, "Response is empty"
            
            self.track_tokens(response)
            print(f"  ✓ Response: {response['response'][:60]}...")
    
    # Test 6: Token Tracking Accuracy
    def test_token_tracking(self):
        """Verify token tracking is working correctly."""
        query = "Find wireless headphones under $60 with good reviews"
        
        print(f"\n  Testing: '{query}'")
        response = self.rag.process_query(query)
        
        assert 'tokens_used' in response, "Token tracking missing"
        assert response['tokens_used'] > 0, "Token count is zero"
        assert 'model' in response, "Model information missing"
        
        tokens = response['tokens_used']
        model = response['model']
        
        print(f"  ✓ Tokens tracked: {tokens}")
        print(f"  ✓ Model used: {model}")
        
        # Estimate cost
        cost = (tokens / 1000) * 0.0015
        print(f"  ✓ Estimated cost: ${cost:.6f}")
        
        self.track_tokens(response)
    
    # Test 7: Error Handling
    def test_error_handling(self):
        """Test graceful error handling."""
        # Test with potentially problematic query
        query = ""
        
        print(f"\n  Testing empty query: '{query}'")
        response = self.rag.process_query(query)
        
        # Should handle gracefully, not crash
        assert response is not None, "Response is None"
        assert 'response' in response, "Response missing 'response' field"
        
        print(f"  ✓ Handled gracefully: {response['type']}")
    
    # Test 8: Response Quality Check
    def test_response_quality(self):
        """Test response quality metrics."""
        query = "I'm looking for running shoes under $60 with good cushioning"
        
        print(f"\n  Testing: '{query}'")
        response = self.rag.process_query(query)
        
        # Quality checks
        response_text = response['response']
        
        # Should be substantive (not too short)
        assert len(response_text) > 50, "Response too short for quality check"
        
        # Should be in English
        assert any(word in response_text.lower() for word in ['shoe', 'running', 'cushion', 'found', 'recommend']), \
            "Response doesn't contain relevant keywords"
        
        # Should be properly formatted (no obvious errors)
        assert not response_text.startswith("Error"), "Response starts with 'Error'"
        assert not response_text.startswith("None"), "Response starts with 'None'"
        
        print(f"  ✓ Response quality checks passed")
        print(f"  ✓ Length: {len(response_text)} characters")
        
        self.track_tokens(response)
    
    # Test 9: Performance Test
    def test_performance(self):
        """Test response time performance."""
        query = "Find blue dress under $50"
        
        print(f"\n  Testing: '{query}'")
        
        start_time = time.time()
        response = self.rag.process_query(query)
        end_time = time.time()
        
        response_time = end_time - start_time
        
        # Should respond within reasonable time (5 seconds for LLM call)
        assert response_time < 10, f"Response too slow: {response_time:.2f}s"
        
        print(f"  ✓ Response time: {response_time:.2f} seconds")
        
        if response_time < 3:
            print("  ✓ Performance: Excellent")
        elif response_time < 5:
            print("  ✓ Performance: Good")
        else:
            print("  ⚠ Performance: Acceptable but could be optimized")
        
        self.track_tokens(response)
    
    # Test 10: Fallback Mechanism
    def test_fallback_mechanism(self):
        """Test fallback to non-LLM responses."""
        print("\n  Testing fallback with LLM disabled...")
        
        # Create RAG system without LLM
        rag_no_llm = RAGSystemWithLLM(
            client=self.client,
            max_products=3,
            use_llm=False
        )
        
        query = "Find running shoes under $60"
        response = rag_no_llm.process_query(query)
        
        assert response is not None, "Fallback response is None"
        assert response['type'] == 'product_search', "Fallback didn't return product search"
        assert 'tokens_used' not in response or response.get('tokens_used', 0) == 0, \
            "Fallback shouldn't use LLM tokens"
        
        print(f"  ✓ Fallback mechanism works")
        print(f"  ✓ Response: {response['response'][:80]}...")
    
    def print_summary(self):
        """Print test summary."""
        print("\n" + "="*70)
        print("TEST SUMMARY")
        print("="*70)
        
        total_tests = self.test_results['passed'] + self.test_results['failed']
        pass_rate = (self.test_results['passed'] / total_tests * 100) if total_tests > 0 else 0
        
        print(f"\nTotal Tests: {total_tests}")
        print(f"✅ Passed: {self.test_results['passed']}")
        print(f"❌ Failed: {self.test_results['failed']}")
        print(f"📊 Pass Rate: {pass_rate:.1f}%")
        
        print(f"\n💰 Resource Usage:")
        print(f"  • Total Tokens: {self.test_results['total_tokens']}")
        print(f"  • Estimated Cost: ${self.test_results['total_cost']:.4f}")
        
        if self.test_results['errors']:
            print(f"\n❌ Failed Tests:")
            for error in self.test_results['errors']:
                print(f"  • {error['test']}: {error['error']}")
        
        print("\n" + "="*70)
        
        if self.test_results['failed'] == 0:
            print("🎉 ALL TESTS PASSED! LLM Integration is fully functional.")
        else:
            print("⚠️  Some tests failed. Please review errors above.")
        
        print("="*70)
    
    def run_all_tests(self):
        """Run all tests in sequence."""
        if not self.setup():
            return
        
        try:
            # Run all test methods
            self.run_test("1. Greeting Query", self.test_greeting)
            self.run_test("2. FAQ Queries with LLM", self.test_faq)
            self.run_test("3. Product Search (Natural Language)", self.test_product_search_natural)
            self.run_test("4. Creative/Styling Query", self.test_creative_query)
            self.run_test("5. Thank You Query", self.test_thank_you)
            self.run_test("6. Token Tracking Accuracy", self.test_token_tracking)
            self.run_test("7. Error Handling", self.test_error_handling)
            self.run_test("8. Response Quality Check", self.test_response_quality)
            self.run_test("9. Performance Test", self.test_performance)
            self.run_test("10. Fallback Mechanism", self.test_fallback_mechanism)
            
            # Print summary
            self.print_summary()
            
        finally:
            self.teardown()


def main():
    """Main entry point."""
    tester = LLMIntegrationTester()
    tester.run_all_tests()


if __name__ == "__main__":
    main()
