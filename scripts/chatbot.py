"""
Interactive Chatbot for Amazon Product Search and Reviews.
"""
import sys
import os
import re
import time
import threading

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import weaviate
from src.rag.rag_system import RAGSystemWithLLM
from src.rag.review_retriever import get_top_reviews
from config.config import (
    WEAVIATE_CONFIG,
    RAG_CONFIG,
    CHATBOT_CONFIG,
    LLM_CONFIG,
    SEARCH_CONFIG
)


def parse_features(features_data) -> list:
    """
    Parse features from Weaviate format to a list of individual features.
    
    Features in Weaviate are stored as a single string with features 
    separated by various delimiters. This function splits them properly.
    """
    if not features_data:
        return []
    
    if isinstance(features_data, list):
        return features_data
    
    if isinstance(features_data, str):
        # Split by common delimiters in Amazon product features
        # Usually separated by sentences or bullet-like patterns
        features_str = features_data.strip()
        
        # Try to split by common patterns
        # Pattern 1: Split by capitalized words that start a new feature
        # Pattern 2: Split by common feature separators
        
        # First, try splitting by known product attribute patterns
        split_patterns = [
            r'(?<=[.!?])\s+(?=[A-Z])',  # Sentence endings followed by caps
            r'\s{2,}',  # Multiple spaces
        ]
        
        features = [features_str]
        for pattern in split_patterns:
            new_features = []
            for f in features:
                parts = re.split(pattern, f)
                new_features.extend(parts)
            features = new_features
        
        # Clean up and filter
        features = [f.strip() for f in features if f.strip() and len(f.strip()) > 10]
        
        # If we still have just one long string, try to intelligently split
        if len(features) == 1 and len(features[0]) > 100:
            # Look for bullet-like patterns or feature keywords
            text = features[0]
            # Split on common feature starting words
            parts = re.split(r'(?:^|\s)(?=(?:COMFORTABLE|ADJUSTABLE|SEAMLESS|COLORS|STYLE|MADE|DESIGNED|PERFECT|GREAT|INCLUDES|FEATURES|QUALITY|DURABLE|BREATHABLE|LIGHTWEIGHT|EASY|SOFT|STRETCH|CLASSIC|MODERN|PREMIUM|MULTI|HIGH|LOW)[A-Z\s&-]+:)', text, flags=re.IGNORECASE)
            if len(parts) > 1:
                features = [p.strip() for p in parts if p.strip() and len(p.strip()) > 10]
        
        return features[:8]  # Limit to 8 features max
    
    return []


class ProgressSpinner:
    """
    Simple progress spinner for long-running operations.
    
    Usage:
        with ProgressSpinner("Searching"):
            # long operation
    """
    
    SPINNER_CHARS = ['|', '/', '-', '\\']
    
    def __init__(self, message: str = "Processing"):
        self.message = message
        self.running = False
        self.thread = None
        self.spinner_idx = 0
    
    def _spin(self):
        """Background thread for spinner animation."""
        while self.running:
            char = self.SPINNER_CHARS[self.spinner_idx % len(self.SPINNER_CHARS)]
            sys.stdout.write(f'\r{self.message}... {char}')
            sys.stdout.flush()
            self.spinner_idx += 1
            time.sleep(0.15)
    
    def start(self):
        """Start the spinner."""
        self.running = True
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()
    
    def stop(self, final_message: str = None):
        """Stop the spinner and optionally show a final message."""
        self.running = False
        if self.thread:
            self.thread.join(timeout=0.5)
        # Clear spinner line
        sys.stdout.write('\r' + ' ' * (len(self.message) + 10) + '\r')
        sys.stdout.flush()
        if final_message:
            print(final_message)
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        return False


class AmazonChatbot:
    """Interactive chatbot for Amazon product search."""
    
    def __init__(self, use_llm: bool = True):
        """Initialize chatbot."""
        self.client = None
        self.rag = None
        self.conversation_history = []
        self.max_history = CHATBOT_CONFIG['max_conversation_history']
        self.use_llm = use_llm
        self.last_products = []  # Store products from last search for drill-down
        
        # Pagination state
        self.all_products = []  # All products from last search
        self.current_page = 0
        self.page_size = 3  # Products per page
        self.last_response = None  # Store last response for pagination context
        
    def connect(self):
        """Connect to Weaviate."""
        try:
            self.client = weaviate.connect_to_local(
                host=WEAVIATE_CONFIG['host'],
                port=WEAVIATE_CONFIG['port'],
                grpc_port=WEAVIATE_CONFIG['grpc_port']
            )
            
            # Initialize RAG system with LLM
            self.rag = RAGSystemWithLLM(
                client=self.client,
                max_products=RAG_CONFIG['max_products'],
                max_reviews_per_product=RAG_CONFIG['max_reviews_per_product'],
                max_context_tokens=RAG_CONFIG['max_context_tokens'],
                min_rating_default=RAG_CONFIG['min_rating_default'],
                search_limit=RAG_CONFIG['search_limit'],
                use_compact_mode=RAG_CONFIG['use_compact_mode'],
                use_llm=self.use_llm,
                search_method=SEARCH_CONFIG.get('search_method', 'rrf')
            )
            
            llm_status = "enabled" if self.use_llm else "disabled"
            print(f"✓ Connected to Weaviate successfully! (LLM: {llm_status})")
            return True
            
        except Exception as e:
            print(f"✗ Failed to connect to Weaviate: {e}")
            print("\nMake sure Weaviate is running:")
            print("  docker compose up -d")
            return False
    
    def disconnect(self):
        """Disconnect from Weaviate."""
        if self.client:
            self.client.close()
            print("\n✓ Disconnected from Weaviate")
    
    def add_to_history(self, user_query: str, response: dict):
        """Add interaction to conversation history."""
        self.conversation_history.append({
            'query': user_query,
            'response': response
        })
        
        # Keep only recent history
        if len(self.conversation_history) > self.max_history:
            self.conversation_history = self.conversation_history[-self.max_history:]
    
    def display_response(self, response: dict):
        """Display formatted response to user."""
        response_type = response['type']
        
        # Store products for drill-down and pagination
        if response.get('products'):
            self.last_products = response['products']
            self.all_products = response['products']
            self.current_page = 0
            self.last_response = response
        
        # Display LLM-generated natural language response
        print(f"{response['response']}")
        
        # Show token usage if LLM was used
        if self.use_llm and response.get('tokens_used'):
            tokens = response['tokens_used']
            model = response.get('model', 'unknown')
            print(f"\n[Token usage: {tokens} | Model: {model}]")
        
        # For simple responses, just show the text
        if response_type in ['greeting', 'thank_you', 'faq', 'no_results', 'error']:
            print()
            return
        
        # ================================================================
        # Handle EXPERIENCE/ASPECT search responses (Review-First Display)
        # ================================================================
        if response_type in ['experience_search', 'aspect_search']:
            self._display_experience_response(response)
            return
        
        # ================================================================
        # Handle COMPARISON responses
        # ================================================================
        if response_type == 'comparison':
            self._display_comparison_response(response)
            return
        
        # ================================================================
        # Handle PRODUCT search responses (Product-First Display)
        # ================================================================
        if response_type == 'product_search':
            self._display_product_response(response)
            return
        
        # Fallback for unknown types
        print()
    
    def _display_experience_response(self, response: dict):
        """
        Display response for experience/aspect queries.
        
        Emphasizes customer reviews and experiences over product details.
        """
        detected_aspect = response.get('detected_aspect')
        reviews = response.get('reviews', [])
        products = response.get('products', [])
        reviews_by_product = response.get('reviews_by_product', {})
        total_reviews = response.get('total_reviews_found', len(reviews))
        unique_products = response.get('unique_products_found', len(products))
        
        # Header based on query type
        print(f"\n{'='*70}")
        if detected_aspect:
            print(f"CUSTOMER FEEDBACK ON: {detected_aspect.upper()}")
        else:
            print("CUSTOMER EXPERIENCES")
        print(f"{'='*70}")
        print(f"Found {total_reviews} relevant reviews across {unique_products} products")
        
        # Show top reviews prominently
        if reviews:
            print(f"\n--- What Customers Are Saying ---\n")
            
            displayed_reviews = 0
            for review in reviews[:6]:  # Show up to 6 top reviews
                rating = review.get('rating', 0)
                text = review.get('text', '')
                verified = review.get('verified_purchase', False)
                helpful = review.get('helpful_vote', 0)
                asin = review.get('parent_asin', '')
                
                # Rating display
                stars = '*' * int(rating) + ' ' * (5 - int(rating))
                verified_badge = " [Verified]" if verified else ""
                helpful_text = f" ({helpful} helpful)" if helpful > 0 else ""
                
                print(f"  [{stars}]{verified_badge}{helpful_text}")
                
                # Review text (truncated)
                if len(text) > 250:
                    print(f"  \"{text[:250]}...\"")
                else:
                    print(f"  \"{text}\"")
                
                print()
                displayed_reviews += 1
        
        # Show related products (compact view)
        if products:
            print(f"--- Products These Reviews Are About ---\n")
            
            for i, product in enumerate(products, 1):
                title = product.get('title', 'Unknown')[:55]
                price = product.get('price', 0)
                rating = product.get('average_rating', 0)
                rating_count = product.get('rating_number', 0)
                asin = product.get('parent_asin', '')
                
                print(f"  {i}. {title}...")
                print(f"     ${price:.2f} | {rating:.1f}/5 stars ({rating_count:,} ratings)")
                
                # Show brief review count for this product
                product_reviews = reviews_by_product.get(asin, [])
                if product_reviews:
                    print(f"     {len(product_reviews)} relevant review(s) found")
                print()
        
        print(f"{'='*70}")
        print(f"Tip: Ask follow-up questions like 'tell me more about product 1'")
        print(f"{'='*70}\n")
    
    def _display_comparison_response(self, response: dict):
        """
        Display response for product comparison queries.
        
        Shows products side-by-side with key comparison metrics.
        """
        products = response.get('products', [])
        reviews_by_product = response.get('reviews_by_product', {})
        
        print(f"\n{'='*70}")
        print("PRODUCT COMPARISON")
        print(f"{'='*70}")
        print(f"Comparing {len(products)} products\n")
        
        # Comparison table header
        print(f"{'Option':<8} {'Price':<10} {'Rating':<12} {'Reviews':<10}")
        print("-" * 45)
        
        for i, product in enumerate(products, 1):
            price = f"${product['price']:.2f}"
            rating = f"{product['average_rating']:.1f}/5"
            review_count = f"{product.get('rating_number', 0):,}"
            print(f"{i:<8} {price:<10} {rating:<12} {review_count:<10}")
        
        print()
        
        # Detailed view for each product
        for i, product in enumerate(products, 1):
            print(f"\n--- Option {i}: {product['title'][:55]}... ---")
            print(f"    ID: {product['parent_asin']}")
            print(f"    Price: ${product['price']:.2f}")
            print(f"    Rating: {product['average_rating']:.1f}/5.0 ({product.get('rating_number', 0):,} total)")
            
            # Features
            features = parse_features(product.get('features', ''))
            if features:
                print(f"    Key Feature: {features[0][:70]}...")
            
            # Top review
            reviews = reviews_by_product.get(product['parent_asin'], [])
            if reviews:
                top_review = reviews[0]
                print(f"    Top Review ({top_review['rating']}/5): \"{top_review['text'][:100]}...\"")
        
        print(f"\n{'='*70}")
        print("Tip: Ask 'tell me more about option 1' or 'which is better for comfort?'")
        print(f"{'='*70}\n")

    def _display_product_response(self, response: dict):
        """
        Display response for product search queries.
        
        Shows product details prominently with reviews as supporting info.
        Only shows first page_size products; use 'more' for additional results.
        """
        products = response['products']
        reviews_by_product = response.get('reviews_by_product', {})
        
        # Only display first page_size products
        products_to_show = products[:self.page_size]
        
        for i, product in enumerate(products_to_show, 1):
            print(f"\n{'='*70}")
            print(f"Product {i}: {product['title']}")
            print(f"{'='*70}")
            print(f"Price: ${product['price']:.2f}")
            print(f"Rating: {product['average_rating']:.1f}/5.0 ({product['rating_number']:,} ratings)")
            
            # Show features if available
            features = parse_features(product.get('features', ''))
            if features:
                print(f"\nKey Features:")
                for feature in features[:3]:
                    print(f"  • {feature[:80]}{'...' if len(feature) > 80 else ''}")
            
            # Show top reviews
            reviews = reviews_by_product.get(product['parent_asin'], [])
            if reviews:
                print(f"\nTop Customer Reviews:")
                for j, review in enumerate(reviews[:3], 1):
                    print(f"\n  Review {j} ({review['rating']}/5 stars):")
                    review_text = review['text']
                    # Display first 200 chars
                    if len(review_text) > 200:
                        print(f"  {review_text[:200]}...")
                    else:
                        print(f"  {review_text}")
                    
                    if review.get('verified_purchase'):
                        print(f"  [Verified Purchase]")
                    
                    helpful_vote = review.get('helpful_vote', 0)
                    if helpful_vote > 0:
                        print(f"  {helpful_vote} people found this helpful")
        
        print(f"\n{'='*70}")
        print(f"Total products found: {response['total_results']}")
        if not self.use_llm:
            print(f"Context tokens: {response['token_count']}")
        
        # Show pagination hint if more results available
        total_products = len(self.all_products)
        displayed = min(self.page_size, total_products)
        if total_products > displayed:
            print(f"\nShowing {displayed} of {total_products} products. Type 'more' or 'next' to see more.")
        print(f"{'='*70}\n")
    
    def _check_pagination(self, user_input: str) -> bool:
        """
        Check if user is requesting more results.
        
        Args:
            user_input: User's input
            
        Returns:
            True if pagination request detected
        """
        if not self.all_products:
            return False
        
        query_lower = user_input.lower().strip()
        
        pagination_commands = [
            'more', 'next', 'show more', 'more results', 'more products',
            'next page', 'continue', 'show next', 'see more'
        ]
        
        return query_lower in pagination_commands
    
    def _show_next_page(self):
        """Display the next page of products."""
        if not self.all_products:
            print("\nBot: No products to show. Try searching for something first.\n")
            return
        
        total_products = len(self.all_products)
        start_idx = (self.current_page + 1) * self.page_size
        
        # Check if there are more products to show
        if start_idx >= total_products:
            print("\nBot: No more products to show. You've seen all results.")
            print("Tip: Try a new search or ask 'tell me more about product X' for details.\n")
            return
        
        # Move to next page
        self.current_page += 1
        end_idx = min(start_idx + self.page_size, total_products)
        
        # Get products for this page
        page_products = self.all_products[start_idx:end_idx]
        
        # Update last_products to include all shown so far for drill-down
        shown_products = self.all_products[:end_idx]
        self.last_products = shown_products
        
        print(f"\nBot: Here are more products ({start_idx + 1}-{end_idx} of {total_products}):\n")
        
        reviews_by_product = self.last_response.get('reviews_by_product', {}) if self.last_response else {}
        
        for i, product in enumerate(page_products, start_idx + 1):
            print(f"{'='*70}")
            print(f"Product {i}: {product['title']}")
            print(f"{'='*70}")
            print(f"Price: ${product['price']:.2f}")
            print(f"Rating: {product['average_rating']:.1f}/5.0 ({product.get('rating_number', 0):,} ratings)")
            
            # Show features if available
            features = parse_features(product.get('features', ''))
            if features:
                print(f"\nKey Features:")
                for feature in features[:2]:
                    print(f"  • {feature[:80]}{'...' if len(feature) > 80 else ''}")
            
            # Show top review if available
            reviews = reviews_by_product.get(product['parent_asin'], [])
            if reviews:
                top_review = reviews[0]
                print(f"\nTop Review ({top_review['rating']}/5): \"{top_review['text'][:150]}...\"")
            print()
        
        # Show pagination status
        remaining = total_products - end_idx
        if remaining > 0:
            print(f"{'='*70}")
            print(f"Showing products {start_idx + 1}-{end_idx} of {total_products}. {remaining} more available.")
            print("Type 'more' or 'next' to see more, or 'product X' for details.")
            print(f"{'='*70}\n")
        else:
            print(f"{'='*70}")
            print(f"All {total_products} products shown.")
            print("Type 'product X' for detailed view, or start a new search.")
            print(f"{'='*70}\n")

    def _check_drill_down(self, user_input: str) -> dict:
        """
        Check if user is asking for details about a specific product.
        
        Patterns supported:
        - "tell me more about product 1"
        - "details on option 2"
        - "more info on 3"
        - "show product 1"
        - "product 2 details"
        
        Args:
            user_input: User's query
            
        Returns:
            Product dict if drill-down detected, None otherwise
        """
        if not self.last_products:
            return None
        
        query_lower = user_input.lower()
        
        # Patterns to detect drill-down requests
        patterns = [
            r'(?:tell\s+me\s+)?(?:more\s+)?(?:about|on)\s+(?:product|option|item)?\s*#?(\d+)',
            r'(?:details?|info(?:rmation)?)\s+(?:on|about|for)\s+(?:product|option|item)?\s*#?(\d+)',
            r'(?:show|view|see)\s+(?:product|option|item)?\s*#?(\d+)',
            r'(?:product|option|item)\s*#?(\d+)\s+(?:details?|info)',
            r'^#?(\d+)$',  # Just a number
            r'(?:more\s+on|about)\s+#?(\d+)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, query_lower)
            if match:
                product_num = int(match.group(1))
                # Check if valid product number
                if 1 <= product_num <= len(self.last_products):
                    return self.last_products[product_num - 1]
        
        return None
    
    def _display_product_details(self, product: dict):
        """
        Display detailed information about a specific product.
        
        Args:
            product: Product dictionary
        """
        # Show spinner while loading details
        spinner = ProgressSpinner("Loading product details")
        spinner.start()
        
        try:
            # Fetch reviews in advance
            reviews = get_top_reviews(
                self.client,
                parent_asin=product['parent_asin'],
                limit=5,
                verified_only=False
            )
        except Exception:
            reviews = []
        finally:
            spinner.stop()
        
        print(f"\nBot: Here are the detailed information for this product:\n")
        
        print(f"{'='*70}")
        print(f"PRODUCT DETAILS")
        print(f"{'='*70}")
        
        # Basic info
        print(f"\n{product['title']}")
        print(f"\nProduct ID: {product['parent_asin']}")
        print(f"Price: ${product['price']:.2f}")
        print(f"Rating: {product['average_rating']:.1f}/5.0 ({product.get('rating_number', 0):,} total reviews)")
        
        # Categories
        categories = product.get('main_category', '')
        if categories:
            print(f"Category: {categories}")
        
        # All features
        features = parse_features(product.get('features', ''))
        if features:
            print(f"\n--- Features ---")
            for i, feature in enumerate(features[:8], 1):
                print(f"  {i}. {feature}")
        
        # Description
        description = product.get('description', [])
        if description:
            desc_text = ' '.join(description) if isinstance(description, list) else description
            print(f"\n--- Description ---")
            if len(desc_text) > 400:
                print(f"  {desc_text[:400]}...")
            else:
                print(f"  {desc_text}")
        
        # Display fetched reviews
        print(f"\n--- Customer Reviews ---")
        if reviews:
            for i, review in enumerate(reviews, 1):
                rating = review.get('rating', 0)
                text = review.get('text', '')
                title = review.get('title', '')
                verified = review.get('verified_purchase', False)
                helpful = review.get('helpful_vote', 0)
                
                stars = '*' * int(rating) + ' ' * (5 - int(rating))
                verified_badge = " [Verified]" if verified else ""
                helpful_text = f" | {helpful} found helpful" if helpful > 0 else ""
                
                print(f"\n  Review {i}: [{stars}]{verified_badge}{helpful_text}")
                if title:
                    print(f"  Title: \"{title}\"")
                
                # Show more text for drill-down
                if len(text) > 400:
                    print(f"  \"{text[:400]}...\"")
                else:
                    print(f"  \"{text}\"")
        else:
            print("  No reviews available for this product.")
        
        print(f"\n{'='*70}")
        print("Tip: Ask questions like 'is this comfortable?' or 'compare with others'")
        print(f"{'='*70}\n")

    def show_help(self):
        """Show help information."""
        print("\n" + "="*70)
        print("AMAZON SHOPPING ASSISTANT - HELP")
        print("="*70)
        llm_status = "(AI-powered 🤖)" if self.use_llm else "(Standard mode)"
        print(f"\nMode: {llm_status}")
        print("\nWhat I can do:")
        print("  • Find products based on your search")
        print("  • Provide personalized recommendations")
        print("  • Create outfit and styling suggestions")
        print("  • Filter by price (e.g., 'under $50', '$20-$80')")
        print("  • Filter by rating (e.g., '4+ stars', 'highly rated')")
        print("  • Answer questions about returns, shipping, tracking")
        print("\nExample queries:")
        print("  • 'I need a comfortable blue dress for summer under $50'")
        print("  • 'Find running shoes with excellent reviews'")
        print("  • 'Create a stylish summer outfit for a beach party'")
        print("  • 'Wireless headphones between $30 and $80 for gym'")
        print("  • 'What is the return policy?'")
        print("  • 'How do I track my order?'")
        print("\nAfter searching, you can:")
        print("  • 'more' or 'next' - Show more products (pagination)")
        print("  • 'tell me more about product 1' - Get detailed product view")
        print("  • 'compare these products' - Compare search results")
        print("  • 'is it comfortable?' - Ask about customer experiences")
        print("\nCommands:")
        print("  • 'help' - Show this help message")
        print("  • 'history' - Show recent conversation")
        print("  • 'clear' - Clear conversation history")
        print("  • 'exit' or 'quit' - Exit chatbot")
        print("="*70 + "\n")
    
    def show_history(self):
        """Show conversation history."""
        if not self.conversation_history:
            print("\nNo conversation history yet.\n")
            return
        
        print("\n" + "="*70)
        print("CONVERSATION HISTORY")
        print("="*70)
        
        for i, item in enumerate(self.conversation_history, 1):
            print(f"\n{i}. You: {item['query']}")
            print(f"   Bot: {item['response']['response'][:100]}...")
        
        print("\n" + "="*70 + "\n")
    
    def clear_history(self):
        """Clear conversation history."""
        self.conversation_history = []
        print("\n✓ Conversation history cleared.\n")
    
    def run(self):
        """Run interactive chatbot loop."""
        # Welcome message
        print("\n" + "="*70)
        print("AMAZON SHOPPING ASSISTANT")
        if self.use_llm:
            print("Powered by AI 🤖")
        print("="*70)
        print(f"\n{CHATBOT_CONFIG['welcome_message']}")
        print("\nType 'help' for usage instructions or 'exit' to quit.\n")
        
        # Connect to Weaviate
        if not self.connect():
            return
        
        # Main conversation loop
        try:
            while True:
                # Get user input
                user_input = input("You: ").strip()
                
                # Check for empty input
                if not user_input:
                    continue
                
                # Check for commands
                if user_input.lower() in ['exit', 'quit', 'bye']:
                    print(f"\n{CHATBOT_CONFIG['goodbye_message']}\n")
                    break
                
                if user_input.lower() == 'help':
                    self.show_help()
                    continue
                
                if user_input.lower() == 'history':
                    self.show_history()
                    continue
                
                if user_input.lower() == 'clear':
                    self.clear_history()
                    continue
                
                # Check for pagination commands (more, next, show more)
                if self._check_pagination(user_input):
                    self._show_next_page()
                    continue
                
                # Check for drill-down queries (e.g., "tell me more about product 1")
                drill_down_result = self._check_drill_down(user_input)
                if drill_down_result:
                    self._display_product_details(drill_down_result)
                    continue
                
                # Process query through RAG system
                try:
                    # Show progress spinner during processing
                    spinner = ProgressSpinner("Searching")
                    spinner.start()
                    
                    try:
                        # Pass conversation history for context-aware responses
                        start_time = time.time()
                        
                        response = self.rag.process_query(
                            user_input, 
                            conversation_history=self.conversation_history
                        )
                        
                        elapsed_ms = (time.time() - start_time) * 1000
                    finally:
                        spinner.stop()
                    
                    # Show timing - fast path queries (~2ms) vs LLM queries (~3000ms)
                    # Try to get classification method from response or query_info
                    classification_method = response.get('classification_method') or \
                                           response.get('query_info', {}).get('method', 'unknown')
                    print(f"\n[{elapsed_ms:.0f}ms | {classification_method}]")
                    print("\nBot: ", end='')
                    
                    # Add to history
                    self.add_to_history(user_input, response)
                    
                    # Display response
                    self.display_response(response)
                    
                except Exception as e:
                    print(f"\n{CHATBOT_CONFIG['error_message']}")
                    print(f"Error details: {e}\n")
        
        except KeyboardInterrupt:
            print(f"\n\n{CHATBOT_CONFIG['goodbye_message']}\n")
        
        finally:
            self.disconnect()


def main():
    """Main entry point."""
    chatbot = AmazonChatbot()
    chatbot.run()


if __name__ == "__main__":
    main()
