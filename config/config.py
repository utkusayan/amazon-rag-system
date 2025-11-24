"""
Configuration settings for the Amazon Reviews RAG project.
"""
from pathlib import Path
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
SRC_DIR = PROJECT_ROOT / 'src'

# Data files
PRODUCTS_FILE = DATA_DIR / 'meta_Clothing_Shoes_and_Jewelry.jsonl'
REVIEWS_FILE = DATA_DIR / 'Clothing_Shoes_and_Jewelry.jsonl'
SAMPLED_PRODUCTS_FILE = DATA_DIR / 'sampled_products.jsonl'
SAMPLED_REVIEWS_FILE = DATA_DIR / 'sampled_reviews.jsonl'
SAMPLING_INFO_FILE = DATA_DIR / 'sampling_info.json'

# Filtering criteria
FILTER_CONFIG = {
    'max_products': 50000,
    'min_rating_count': 20,
    'min_avg_rating': 3.0,
    'min_price': 5.0,
    'max_price': 500.0,
    'verified_only': True,
    'min_text_length': 50
}

# Weaviate configuration
WEAVIATE_CONFIG = {
    'host': 'localhost',
    'port': 8079,
    'grpc_port': 50051
}

# Collection names
PRODUCTS_COLLECTION = 'AmazonProducts'
REVIEWS_COLLECTION = 'AmazonReviews'

# Batch loading settings
BATCH_CONFIG = {
    'batch_size': 100,
    'concurrent_requests': 4
}

# RAG settings
RAG_CONFIG = {
    'max_products': 3,
    'max_reviews_per_product': 5,
    'max_context_tokens': 500,
    'min_rating_default': 3.5,
    'search_limit': 10,
    'use_compact_mode': False,
    'review_sort_by': 'helpful_vote',  # or 'rating', 'timestamp'
}

# Search settings
SEARCH_CONFIG = {
    'bm25_limit': 10,
    'min_rating_default': 3.5,
    'max_price_default': 1000.0,
    'verified_reviews_only': True,
    'min_review_text_length': 30
}

# FAQ responses
FAQ_CONFIG = {
    'enable_faq': True,
    'faq_responses': {
        'return': "Our return policy allows returns within 30 days of purchase. Items must be unused and in original packaging. Contact customer service to initiate a return.",
        'shipping': "We offer free shipping on orders over $25. Standard shipping takes 5-7 business days. Express shipping (2-3 days) is available for an additional fee.",
        'track': "You can track your order using the tracking number sent to your email. Visit our website and enter the tracking number in the 'Track Order' section.",
        'payment': "We accept all major credit cards, debit cards, PayPal, and Amazon Pay. All transactions are secure and encrypted.",
        'warranty': "Most products come with a manufacturer's warranty. Warranty details are provided on the product page. Extended warranties may be available for purchase.",
        'contact': "You can contact us via email at support@amazon.com or call our customer service at 1-888-280-4331 (24/7 support available).",
    }
}

# Chatbot settings
CHATBOT_CONFIG = {
    'welcome_message': "Hello! I'm your Amazon shopping assistant. I can help you find products, answer questions about returns, shipping, and more.",
    'goodbye_message': "Thank you for using Amazon shopping assistant. Have a great day!",
    'error_message': "I'm sorry, I encountered an error. Please try again.",
    'max_conversation_history': 10
}

# LLM Configuration
LLM_CONFIG = {
    'provider': 'openai',  # 'together', 'openai', or 'local'
    'api_key': os.getenv('OPENAI_API_KEY'),  # Load from environment variable
    'model': os.getenv('OPENAI_MODEL', 'gpt-3.5-turbo'),  # Default model for general queries (fast & cheap)
    'creative_model': os.getenv('OPENAI_CREATIVE_MODEL', 'gpt-4o-mini'),  # For creative/complex queries (better quality)
    'temperature': 0.7,  # Default temperature (0.0 - 1.0)
    'max_tokens': 500,  # Maximum tokens in response
    'top_p': 0.9,  # Nucleus sampling parameter
    'timeout': 30,  # Request timeout in seconds
    'retry_attempts': 3,  # Number of retry attempts on failure
    'enable_streaming': False,  # Enable response streaming (future feature)
}
