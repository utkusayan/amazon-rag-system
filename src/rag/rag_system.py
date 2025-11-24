"""
RAG System Orchestrator - Integrates all RAG components.
"""
import weaviate
from typing import Dict, List, Any, Optional, Tuple
from .product_search import search_products, apply_filters
from .review_retriever import get_top_reviews, get_review_summary
from .context_generator import combine_context, build_compact_context, estimate_token_count
from .query_router import route_query, is_greeting, is_thank_you


class RAGSystemWithLLM:
    """
    Enhanced RAG system with LLM integration for natural language responses.
    """
    
    def __init__(
        self,
        client: weaviate.WeaviateClient,
        llm_client=None,
        max_products: int = 3,
        max_reviews_per_product: int = 5,
        max_context_tokens: int = 500,
        min_rating_default: float = 3.5,
        search_limit: int = 10,
        use_compact_mode: bool = False,
        use_llm: bool = True
    ):
        """
        Initialize RAG system with LLM.
        
        Args:
            client: Connected Weaviate client
            llm_client: LLM client instance (optional, will create if None and use_llm=True)
            max_products: Maximum products to include in context
            max_reviews_per_product: Maximum reviews per product
            max_context_tokens: Maximum tokens for generated context
            min_rating_default: Default minimum rating filter
            search_limit: Number of products to retrieve from search
            use_compact_mode: Use compact context generation
            use_llm: Whether to use LLM for response generation
        """
        self.client = client
        self.max_products = max_products
        self.max_reviews_per_product = max_reviews_per_product
        self.max_context_tokens = max_context_tokens
        self.min_rating_default = min_rating_default
        self.search_limit = search_limit
        self.use_compact_mode = use_compact_mode
        self.use_llm = use_llm
        
        # Initialize LLM client if needed
        self.llm_client = llm_client
        if self.use_llm and self.llm_client is None:
            from ..llm import create_llm_client
            from config.config import LLM_CONFIG
            try:
                self.llm_client = create_llm_client(LLM_CONFIG)
            except Exception as e:
                print(f"Warning: Could not initialize LLM client: {e}")
                print("Falling back to non-LLM mode")
                self.use_llm = False
        
        # FAQ responses (fallback for non-LLM mode)
        self.faq_responses = {
            'return': "Our return policy allows returns within 30 days of purchase. Items must be unused and in original packaging. Contact customer service to initiate a return.",
            'shipping': "We offer free shipping on orders over $25. Standard shipping takes 5-7 business days. Express shipping (2-3 days) is available for an additional fee.",
            'track': "You can track your order using the tracking number sent to your email. Visit our website and enter the tracking number in the 'Track Order' section.",
            'payment': "We accept all major credit cards, debit cards, PayPal, and Amazon Pay. All transactions are secure and encrypted.",
            'warranty': "Most products come with a manufacturer's warranty. Warranty details are provided on the product page. Extended warranties may be available for purchase.",
            'contact': "You can contact us via email at support@amazon.com or call our customer service at 1-888-280-4331 (24/7 support available).",
        }
    
    def _get_faq_response_with_llm(self, query: str) -> Dict[str, Any]:
        """
        Generate FAQ response using LLM.
        
        Args:
            query: User query
            
        Returns:
            Dictionary with LLM-generated response and metadata
        """
        from ..llm.prompt_templates import create_faq_prompt
        
        # Build FAQ context
        faq_context = "\n".join([
            f"Q: {key.replace('_', ' ').title()}\nA: {answer}\n"
            for key, answer in self.faq_responses.items()
        ])
        
        system_prompt, user_prompt = create_faq_prompt(query, faq_context)
        
        try:
            llm_response = self.llm_client.generate_response(
                prompt=user_prompt,
                system_prompt=system_prompt,
                temperature=0.3,  # Low temperature for factual FAQ
                max_tokens=300
            )
            
            return {
                'content': llm_response['content'],
                'tokens_used': llm_response['usage']['total_tokens'],
                'model': llm_response['model']
            }
        except Exception as e:
            # Fallback to keyword matching
            print(f"LLM FAQ generation failed: {e}")
            return {
                'content': self._get_faq_response_keyword(query),
                'tokens_used': 0,
                'model': 'fallback'
            }
    
    def _get_faq_response_keyword(self, query: str) -> str:
        """
        Get FAQ response based on keyword matching (fallback).
        
        Args:
            query: User query
            
        Returns:
            FAQ response string
        """
        query_lower = query.lower()
        
        if 'return' in query_lower or 'refund' in query_lower:
            return self.faq_responses['return']
        elif 'ship' in query_lower or 'delivery' in query_lower or 'arrive' in query_lower:
            return self.faq_responses['shipping']
        elif 'track' in query_lower or 'where is my order' in query_lower:
            return self.faq_responses['track']
        elif 'payment' in query_lower or 'pay' in query_lower or 'credit card' in query_lower:
            return self.faq_responses['payment']
        elif 'warranty' in query_lower or 'guarantee' in query_lower:
            return self.faq_responses['warranty']
        elif 'contact' in query_lower or 'support' in query_lower or 'help' in query_lower:
            return self.faq_responses['contact']
        else:
            return "I'm here to help! You can ask me about products, returns, shipping, order tracking, payment methods, warranties, or contact information."
    
    def _generate_product_response_with_llm(
        self,
        query: str,
        products: List[Dict[str, Any]],
        reviews_by_product: Dict[str, List[Dict[str, Any]]],
        query_type: str = 'product'
    ) -> Dict[str, Any]:
        """
        Generate product recommendation response using LLM.
        
        Args:
            query: User query
            products: List of product dictionaries
            reviews_by_product: Dictionary mapping product ASIN to reviews
            query_type: Type of query ('product' or 'creative')
            
        Returns:
            Dictionary with LLM-generated response and metadata
        """
        from ..llm.prompt_templates import create_product_search_prompt, create_creative_prompt
        
        # Choose appropriate prompt template
        if 'creat' in query.lower() or 'look' in query.lower() or 'outfit' in query.lower() or 'style' in query.lower():
            system_prompt, user_prompt = create_creative_prompt(query, products, reviews_by_product, max_products=self.max_products)
            temperature = 0.8  # Higher temperature for creative responses
        else:
            system_prompt, user_prompt = create_product_search_prompt(query, products, reviews_by_product, max_products=self.max_products)
            temperature = 0.5  # Moderate temperature for product search
        
        try:
            llm_response = self.llm_client.generate_response(
                prompt=user_prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=500
            )
            
            return {
                'content': llm_response['content'],
                'tokens_used': llm_response['usage']['total_tokens'],
                'model': llm_response['model']
            }
        except Exception as e:
            print(f"LLM product response generation failed: {e}")
            # Return a simple formatted response as fallback
            return {
                'content': self._format_product_fallback(products, reviews_by_product),
                'tokens_used': 0,
                'model': 'fallback'
            }
    
    def _format_product_fallback(
        self,
        products: List[Dict[str, Any]],
        reviews_by_product: Dict[str, List[Dict[str, Any]]]
    ) -> str:
        """
        Format product response without LLM (fallback).
        
        Args:
            products: List of products
            reviews_by_product: Reviews by product
            
        Returns:
            Formatted product response string
        """
        if not products:
            return "No products found matching your criteria."
        
        response_parts = [f"Found {len(products)} products. Here are the top recommendations:\n"]
        
        for i, product in enumerate(products[:self.max_products], 1):
            response_parts.append(f"\n{i}. {product['title']}")
            response_parts.append(f"   Price: ${product['price']:.2f}")
            response_parts.append(f"   Rating: {product['average_rating']:.1f}/5.0")
            
            reviews = reviews_by_product.get(product['parent_asin'], [])
            if reviews:
                top_review = reviews[0]
                review_text = top_review['text'][:100]
                if len(top_review['text']) > 100:
                    review_text += "..."
                response_parts.append(f"   Customer says: \"{review_text}\"")
        
        return "\n".join(response_parts)
    
    def process_query(self, user_query: str) -> Dict[str, Any]:
        """
        Process user query through complete RAG pipeline with LLM.
        
        Args:
            user_query: Natural language query from user
            
        Returns:
            Response dictionary with LLM-generated response, context, products, and metadata
        """
        # Handle greetings
        if is_greeting(user_query):
            return {
                'type': 'greeting',
                'response': "Hello! I'm your Amazon shopping assistant. I can help you find products, answer questions about returns, shipping, and more. What are you looking for today?",
                'products': [],
                'context': '',
                'query_info': {'original_query': user_query},
                'tokens_used': 0
            }
        
        # Handle thank you
        if is_thank_you(user_query):
            return {
                'type': 'thank_you',
                'response': "You're welcome! Feel free to ask if you need anything else.",
                'products': [],
                'context': '',
                'query_info': {'original_query': user_query},
                'tokens_used': 0
            }
        
        # Route query and extract parameters
        query_type, params = route_query(user_query)
        
        # Handle FAQ queries
        if query_type == 'faq':
            if self.use_llm:
                faq_result = self._get_faq_response_with_llm(user_query)
                return {
                    'type': 'faq',
                    'response': faq_result['content'],
                    'products': [],
                    'context': '',
                    'query_info': params,
                    'tokens_used': faq_result['tokens_used'],
                    'model': faq_result.get('model', 'unknown')
                }
            else:
                faq_response = self._get_faq_response_keyword(user_query)
                return {
                    'type': 'faq',
                    'response': faq_response,
                    'products': [],
                    'context': '',
                    'query_info': params,
                    'tokens_used': 0
                }
        
        # Handle product search queries
        search_keywords = params.get('search_keywords', '')
        min_price = params.get('min_price')
        max_price = params.get('max_price')
        min_rating = params.get('min_rating', self.min_rating_default)
        category = params.get('category')
        
        # If no search keywords, return helpful message
        if not search_keywords or len(search_keywords.strip()) < 2:
            return {
                'type': 'error',
                'response': "I couldn't understand what product you're looking for. Could you please provide more details?",
                'products': [],
                'context': '',
                'query_info': params,
                'tokens_used': 0
            }
        
        # Search for products
        try:
            if min_price or max_price or min_rating or category:
                products = apply_filters(
                    self.client,
                    query=search_keywords,
                    min_price=min_price,
                    max_price=max_price,
                    min_rating=min_rating,
                    category=category,
                    limit=self.search_limit
                )
            else:
                products = search_products(
                    self.client,
                    query=search_keywords,
                    limit=self.search_limit
                )
            
            # If no products found
            if not products:
                return {
                    'type': 'no_results',
                    'response': f"I couldn't find any products matching '{search_keywords}'. Try adjusting your filters or search terms.",
                    'products': [],
                    'context': '',
                    'query_info': params,
                    'tokens_used': 0
                }
            
            # Retrieve reviews for top products
            reviews_by_product = {}
            for product in products[:self.max_products]:
                parent_asin = product['parent_asin']
                reviews = get_top_reviews(
                    self.client,
                    parent_asin=parent_asin,
                    limit=self.max_reviews_per_product,
                    verified_only=True
                )
                reviews_by_product[parent_asin] = reviews
            
            # Generate context
            if self.use_compact_mode:
                context = build_compact_context(
                    products=products[:self.max_products],
                    reviews_by_product=reviews_by_product,
                    max_tokens=self.max_context_tokens
                )
            else:
                context = combine_context(
                    products=products[:self.max_products],
                    reviews_by_product=reviews_by_product,
                    max_products=self.max_products,
                    max_reviews_per_product=self.max_reviews_per_product
                )
            
            # Generate LLM response if enabled
            if self.use_llm:
                llm_result = self._generate_product_response_with_llm(
                    user_query,
                    products[:self.max_products],
                    reviews_by_product,
                    query_type
                )
                response_text = llm_result['content']
                tokens_used = llm_result['tokens_used']
                model_used = llm_result.get('model', 'unknown')
            else:
                response_text = f"Found {len(products)} products matching your search. Here are the top {min(len(products), self.max_products)} with customer reviews:"
                tokens_used = 0
                model_used = 'none'
            
            token_count = estimate_token_count(context)
            
            return {
                'type': 'product_search',
                'response': response_text,
                'products': products[:self.max_products],
                'reviews_by_product': reviews_by_product,
                'context': context,
                'token_count': token_count,
                'total_results': len(products),
                'query_info': params,
                'tokens_used': tokens_used,
                'model': model_used
            }
            
        except Exception as e:
            return {
                'type': 'error',
                'response': f"An error occurred while searching: {str(e)}",
                'products': [],
                'context': '',
                'query_info': params,
                'tokens_used': 0
            }


# Original RAGSystem class (kept for backward compatibility)
class RAGSystem:
    """
    Main RAG system that orchestrates product search, review retrieval,
    and context generation for chatbot responses.
    NOTE: Use RAGSystemWithLLM for LLM-powered responses.
    """
    
    def __init__(
        self,
        client: weaviate.WeaviateClient,
        max_products: int = 3,
        max_reviews_per_product: int = 5,
        max_context_tokens: int = 500,
        min_rating_default: float = 3.5,
        search_limit: int = 10,
        use_compact_mode: bool = False
    ):
        """
        Initialize RAG system.
        
        Args:
            client: Connected Weaviate client
            max_products: Maximum products to include in context
            max_reviews_per_product: Maximum reviews per product
            max_context_tokens: Maximum tokens for generated context
            min_rating_default: Default minimum rating filter
            search_limit: Number of products to retrieve from search
            use_compact_mode: Use compact context generation
        """
        self.client = client
        self.max_products = max_products
        self.max_reviews_per_product = max_reviews_per_product
        self.max_context_tokens = max_context_tokens
        self.min_rating_default = min_rating_default
        self.search_limit = search_limit
        self.use_compact_mode = use_compact_mode
        
        # FAQ responses (simple static responses for now)
        self.faq_responses = {
            'return': "Our return policy allows returns within 30 days of purchase. Items must be unused and in original packaging. Contact customer service to initiate a return.",
            'shipping': "We offer free shipping on orders over $25. Standard shipping takes 5-7 business days. Express shipping (2-3 days) is available for an additional fee.",
            'track': "You can track your order using the tracking number sent to your email. Visit our website and enter the tracking number in the 'Track Order' section.",
            'payment': "We accept all major credit cards, debit cards, PayPal, and Amazon Pay. All transactions are secure and encrypted.",
            'warranty': "Most products come with a manufacturer's warranty. Warranty details are provided on the product page. Extended warranties may be available for purchase.",
            'contact': "You can contact us via email at support@amazon.com or call our customer service at 1-888-280-4331 (24/7 support available).",
        }
    
    def _get_faq_response(self, query: str) -> str:
        """
        Get FAQ response based on query keywords.
        
        Args:
            query: User query
            
        Returns:
            FAQ response string
        """
        query_lower = query.lower()
        
        # Check for keyword matches
        if 'return' in query_lower or 'refund' in query_lower:
            return self.faq_responses['return']
        elif 'ship' in query_lower or 'delivery' in query_lower or 'arrive' in query_lower:
            return self.faq_responses['shipping']
        elif 'track' in query_lower or 'where is my order' in query_lower:
            return self.faq_responses['track']
        elif 'payment' in query_lower or 'pay' in query_lower or 'credit card' in query_lower:
            return self.faq_responses['payment']
        elif 'warranty' in query_lower or 'guarantee' in query_lower:
            return self.faq_responses['warranty']
        elif 'contact' in query_lower or 'support' in query_lower or 'help' in query_lower:
            return self.faq_responses['contact']
        else:
            return "I'm here to help! You can ask me about products, returns, shipping, order tracking, payment methods, warranties, or contact information."
    
    def process_query(self, user_query: str) -> Dict[str, Any]:
        """
        Process user query through complete RAG pipeline.
        
        Args:
            user_query: Natural language query from user
            
        Returns:
            Response dictionary with context, products, and metadata
        """
        # Handle greetings
        if is_greeting(user_query):
            return {
                'type': 'greeting',
                'response': "Hello! I'm your Amazon shopping assistant. I can help you find products, answer questions about returns, shipping, and more. What are you looking for today?",
                'products': [],
                'context': '',
                'query_info': {'original_query': user_query}
            }
        
        # Handle thank you
        if is_thank_you(user_query):
            return {
                'type': 'thank_you',
                'response': "You're welcome! Feel free to ask if you need anything else.",
                'products': [],
                'context': '',
                'query_info': {'original_query': user_query}
            }
        
        # Route query and extract parameters
        query_type, params = route_query(user_query)
        
        # Handle FAQ queries
        if query_type == 'faq':
            faq_response = self._get_faq_response(user_query)
            return {
                'type': 'faq',
                'response': faq_response,
                'products': [],
                'context': '',
                'query_info': params
            }
        
        # Handle product search queries
        search_keywords = params.get('search_keywords', '')
        min_price = params.get('min_price')
        max_price = params.get('max_price')
        min_rating = params.get('min_rating', self.min_rating_default)
        category = params.get('category')
        
        # If no search keywords, return helpful message
        if not search_keywords or len(search_keywords.strip()) < 2:
            return {
                'type': 'error',
                'response': "I couldn't understand what product you're looking for. Could you please provide more details?",
                'products': [],
                'context': '',
                'query_info': params
            }
        
        # Search for products
        try:
            if min_price or max_price or min_rating or category:
                # Use filtered search
                products = apply_filters(
                    self.client,
                    query=search_keywords,
                    min_price=min_price,
                    max_price=max_price,
                    min_rating=min_rating,
                    category=category,
                    limit=self.search_limit
                )
            else:
                # Use basic search
                products = search_products(
                    self.client,
                    query=search_keywords,
                    limit=self.search_limit
                )
            
            # If no products found
            if not products:
                return {
                    'type': 'no_results',
                    'response': f"I couldn't find any products matching '{search_keywords}'. Try adjusting your filters or search terms.",
                    'products': [],
                    'context': '',
                    'query_info': params
                }
            
            # Retrieve reviews for top products
            reviews_by_product = {}
            for product in products[:self.max_products]:
                parent_asin = product['parent_asin']
                reviews = get_top_reviews(
                    self.client,
                    parent_asin=parent_asin,
                    limit=self.max_reviews_per_product,
                    verified_only=True
                )
                reviews_by_product[parent_asin] = reviews
            
            # Generate context
            if self.use_compact_mode:
                context = build_compact_context(
                    products=products[:self.max_products],
                    reviews_by_product=reviews_by_product,
                    max_tokens=self.max_context_tokens
                )
            else:
                context = combine_context(
                    products=products[:self.max_products],
                    reviews_by_product=reviews_by_product,
                    max_products=self.max_products,
                    max_reviews_per_product=self.max_reviews_per_product
                )
            
            # Estimate token count
            token_count = estimate_token_count(context)
            
            return {
                'type': 'product_search',
                'response': f"Found {len(products)} products matching your search. Here are the top {min(len(products), self.max_products)} with customer reviews:",
                'products': products[:self.max_products],
                'reviews_by_product': reviews_by_product,
                'context': context,
                'token_count': token_count,
                'total_results': len(products),
                'query_info': params
            }
            
        except Exception as e:
            return {
                'type': 'error',
                'response': f"An error occurred while searching: {str(e)}",
                'products': [],
                'context': '',
                'query_info': params
            }
    
    def get_product_details(self, parent_asin: str, include_reviews: bool = True) -> Dict[str, Any]:
        """
        Get detailed information about a specific product.
        
        Args:
            parent_asin: Product ASIN
            include_reviews: Whether to include reviews
            
        Returns:
            Product details with reviews
        """
        from .product_search import get_product_by_asin
        
        try:
            product = get_product_by_asin(self.client, parent_asin)
            
            if not product:
                return {
                    'type': 'error',
                    'response': f"Product with ASIN {parent_asin} not found.",
                    'product': None
                }
            
            result = {
                'type': 'product_details',
                'product': product
            }
            
            if include_reviews:
                reviews = get_top_reviews(
                    self.client,
                    parent_asin=parent_asin,
                    limit=10,
                    verified_only=True
                )
                summary = get_review_summary(self.client, parent_asin)
                result['reviews'] = reviews
                result['review_summary'] = summary
            
            return result
            
        except Exception as e:
            return {
                'type': 'error',
                'response': f"Error retrieving product details: {str(e)}",
                'product': None
            }
    
    def format_response_for_display(self, response: Dict[str, Any]) -> str:
        """
        Format RAG response for display in chatbot.
        
        Args:
            response: Response dictionary from process_query
            
        Returns:
            Formatted string for display
        """
        response_type = response['type']
        
        if response_type in ['greeting', 'thank_you', 'faq', 'no_results', 'error']:
            return response['response']
        
        if response_type == 'product_search':
            output = [response['response'], ""]
            
            products = response['products']
            reviews_by_product = response.get('reviews_by_product', {})
            
            for i, product in enumerate(products, 1):
                output.append(f"{i}. {product['title']}")
                output.append(f"   Price: ${product['price']:.2f}")
                output.append(f"   Rating: {product['average_rating']:.1f}/5.0")
                
                # Show top review if available
                reviews = reviews_by_product.get(product['parent_asin'], [])
                if reviews:
                    top_review = reviews[0]
                    review_text = top_review['text'][:150]
                    if len(top_review['text']) > 150:
                        review_text += "..."
                    output.append(f"   Top Review: \"{review_text}\"")
                    output.append(f"   Review Rating: {top_review['rating']}/5")
                
                output.append("")
            
            return "\n".join(output)
        
        return str(response)
    
    def update_config(
        self,
        max_products: Optional[int] = None,
        max_reviews_per_product: Optional[int] = None,
        max_context_tokens: Optional[int] = None,
        min_rating_default: Optional[float] = None,
        search_limit: Optional[int] = None,
        use_compact_mode: Optional[bool] = None
    ):
        """
        Update RAG system configuration.
        
        Args:
            max_products: Maximum products in context
            max_reviews_per_product: Maximum reviews per product
            max_context_tokens: Maximum context tokens
            min_rating_default: Default minimum rating
            search_limit: Search result limit
            use_compact_mode: Use compact context mode
        """
        if max_products is not None:
            self.max_products = max_products
        if max_reviews_per_product is not None:
            self.max_reviews_per_product = max_reviews_per_product
        if max_context_tokens is not None:
            self.max_context_tokens = max_context_tokens
        if min_rating_default is not None:
            self.min_rating_default = min_rating_default
        if search_limit is not None:
            self.search_limit = search_limit
        if use_compact_mode is not None:
            self.use_compact_mode = use_compact_mode
