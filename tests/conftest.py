"""
Pytest configuration and shared fixtures for Amazon RAG System tests.

This file is automatically loaded by pytest and provides:
- Common fixtures for all tests
- Test configuration
- Shared mock objects
"""

import pytest
import sys
import os
from unittest.mock import MagicMock, patch
from typing import Dict, List, Any

# Add project root to path for imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Add src directory to path so tests can import modules directly (e.g., 'from rag import...')
SRC_DIR = os.path.join(PROJECT_ROOT, 'src')
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


# ==============================================================================
# WEAVIATE FIXTURES
# ==============================================================================

@pytest.fixture
def mock_weaviate_client():
    """
    Create a mock Weaviate client for testing without database connection.
    
    Usage:
        def test_something(mock_weaviate_client):
            rag = RAGSystem(mock_weaviate_client)
    """
    client = MagicMock()
    
    # Mock collections
    client.collections.get.return_value = MagicMock()
    client.collections.exists.return_value = True
    
    # Mock is_ready
    client.is_ready.return_value = True
    
    return client


@pytest.fixture
def mock_product_collection():
    """Mock Weaviate Product collection."""
    collection = MagicMock()
    
    # Default empty results
    collection.query.bm25.return_value = MagicMock(objects=[])
    collection.query.near_text.return_value = MagicMock(objects=[])
    
    return collection


@pytest.fixture
def mock_review_collection():
    """Mock Weaviate Review collection."""
    collection = MagicMock()
    
    # Default empty results
    collection.query.bm25.return_value = MagicMock(objects=[])
    collection.query.fetch_objects.return_value = MagicMock(objects=[])
    
    return collection


# ==============================================================================
# SAMPLE DATA FIXTURES
# ==============================================================================

@pytest.fixture
def sample_product():
    """Sample product data for testing."""
    return {
        'parent_asin': 'B001TEST01',
        'title': 'Test Running Shoes - Comfortable Athletic Sneakers',
        'description': 'High-quality running shoes with excellent cushioning',
        'price': 79.99,
        'average_rating': 4.5,
        'rating_number': 150,
        'store': 'TestBrand',
        'categories': ['Clothing', 'Shoes', 'Running'],
        'features': ['Breathable mesh', 'Memory foam insole', 'Rubber outsole'],
        'main_image': 'https://example.com/image.jpg'
    }


@pytest.fixture
def sample_products():
    """Multiple sample products for testing."""
    return [
        {
            'parent_asin': 'B001TEST01',
            'title': 'Test Running Shoes',
            'price': 79.99,
            'average_rating': 4.5,
            'rating_number': 150,
        },
        {
            'parent_asin': 'B001TEST02',
            'title': 'Test Hiking Boots',
            'price': 129.99,
            'average_rating': 4.2,
            'rating_number': 89,
        },
        {
            'parent_asin': 'B001TEST03',
            'title': 'Test Casual Sneakers',
            'price': 59.99,
            'average_rating': 4.8,
            'rating_number': 320,
        },
    ]


@pytest.fixture
def sample_review():
    """Sample review data for testing."""
    return {
        'parent_asin': 'B001TEST01',
        'rating': 5.0,
        'title': 'Amazing shoes!',
        'text': 'These shoes are incredibly comfortable. Perfect for running and everyday use.',
        'helpful_vote': 25,
        'verified_purchase': True,
        'user_id': 'USER123',
        'timestamp': 1701388800000,  # Dec 1, 2023
    }


@pytest.fixture
def sample_reviews():
    """Multiple sample reviews for testing."""
    return [
        {
            'parent_asin': 'B001TEST01',
            'rating': 5.0,
            'title': 'Great comfort!',
            'text': 'Very comfortable shoes, great for running.',
            'helpful_vote': 25,
        },
        {
            'parent_asin': 'B001TEST01',
            'rating': 4.0,
            'title': 'Good but runs small',
            'text': 'Nice shoes but they run a bit small. Order half size up.',
            'helpful_vote': 15,
        },
        {
            'parent_asin': 'B001TEST01',
            'rating': 3.0,
            'title': 'Average durability',
            'text': 'Comfortable but started falling apart after 3 months.',
            'helpful_vote': 8,
        },
    ]


# ==============================================================================
# LLM FIXTURES
# ==============================================================================

@pytest.fixture
def mock_llm_client():
    """
    Create a mock LLM client for testing without API calls.
    
    Usage:
        def test_something(mock_llm_client):
            rag = RAGSystemWithLLM(client, mock_llm_client)
    """
    llm_client = MagicMock()
    
    # Mock generate_response
    llm_client.generate_response.return_value = {
        'content': 'This is a mock LLM response for testing purposes.',
        'model': 'gpt-4o-mini',
        'usage': {
            'prompt_tokens': 100,
            'completion_tokens': 50,
            'total_tokens': 150
        }
    }
    
    # Mock is_available
    llm_client.is_available.return_value = True
    
    return llm_client


@pytest.fixture
def mock_llm_response():
    """Sample LLM response structure."""
    return {
        'content': 'Based on customer reviews, these running shoes offer excellent comfort and support.',
        'model': 'gpt-4o-mini',
        'usage': {
            'prompt_tokens': 500,
            'completion_tokens': 100,
            'total_tokens': 600
        }
    }


# ==============================================================================
# QUERY FIXTURES
# ==============================================================================

@pytest.fixture
def sample_queries():
    """Sample queries for different query types."""
    return {
        'greeting': 'Hello!',
        'thanks': 'Thank you so much!',
        'faq_return': 'What is your return policy?',
        'faq_shipping': 'How long does shipping take?',
        'product_search': 'Find me comfortable running shoes under $100',
        'experience': 'Are these shoes comfortable for long runs?',
        'comparison': 'Compare Nike vs Adidas running shoes',
        'durability': 'How is the durability of these boots?',  # Also experience type
        'creative': 'What outfit would go well with these sneakers?',
    }


@pytest.fixture
def query_routing_test_cases():
    """Test cases for query routing."""
    return [
        ('Hi there!', 'greeting'),
        ('Thanks for your help!', 'thanks'),
        ('What is your return policy?', 'faq'),
        ('Find running shoes', 'product'),
        ('Is it comfortable?', 'experience'),
        ('Compare shoe A vs shoe B', 'comparison'),
        ('How is the fit?', 'experience'),  # Now classified as experience
        ('What outfit goes with these?', 'creative'),
    ]


# ==============================================================================
# FAQ FIXTURES
# ==============================================================================

@pytest.fixture
def faq_test_queries():
    """FAQ queries with expected categories."""
    return [
        ('What is your return policy?', 'return'),
        ('How do I get a refund?', 'refund'),
        ('Can I exchange this item?', 'exchange'),
        ('How much is shipping?', 'shipping'),
        ('Do you ship internationally?', 'international_shipping'),
        ('How do I track my order?', 'track'),
        ('When will my package arrive?', 'delivery'),
        ('What payment methods do you accept?', 'payment'),
        ('My card was declined', 'payment_problem'),
        ('How do I apply a promo code?', 'promo_code'),
        ('I have a gift card', 'gift_card'),
        ('How do I access my account?', 'account'),
        ('I forgot my password', 'password'),
        ('How do I delete my account?', 'delete_account'),
        ('Where is the size guide?', 'size_guide'),
        ('How do I clean these shoes?', 'care'),
        ('Is this product authentic?', 'authenticity'),
        ('What warranty does this have?', 'warranty'),
        ('I want to cancel my order', 'cancel_order'),
        ('What is my order status?', 'order_status'),
        ('My order never arrived', 'missing_order'),
        ('Is my payment secure?', 'security'),
        ('I received a suspicious email', 'fraud'),
        ('Can I send this as a gift?', 'gift'),
        ('Do you have subscriptions?', 'subscription'),
        ('How do I leave a review?', 'feedback'),
        ('How can I contact support?', 'contact'),
    ]


# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def create_mock_weaviate_object(properties: Dict[str, Any]):
    """Helper to create mock Weaviate query result object."""
    obj = MagicMock()
    obj.properties = properties
    return obj


def create_mock_query_result(objects: List[Dict[str, Any]]):
    """Helper to create mock Weaviate query result."""
    result = MagicMock()
    result.objects = [create_mock_weaviate_object(obj) for obj in objects]
    return result


# ==============================================================================
# PYTEST CONFIGURATION
# ==============================================================================

def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line(
        "markers", "unit: marks tests as unit tests"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "slow: marks tests as slow running"
    )
    config.addinivalue_line(
        "markers", "requires_weaviate: marks tests that need Weaviate connection"
    )
    config.addinivalue_line(
        "markers", "requires_llm: marks tests that need LLM API key"
    )


# ==============================================================================
# AUTOUSE FIXTURES
# ==============================================================================

@pytest.fixture(autouse=True)
def reset_caches():
    """Reset any caches between tests."""
    yield
    # Clean up after test
    try:
        from src.utils.cache import get_search_cache, get_llm_cache
        get_search_cache().clear()
        get_llm_cache().clear()
    except ImportError:
        pass  # Cache module may not exist yet
