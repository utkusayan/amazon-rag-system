"""
RAG System Orchestrator - Integrates all RAG components.
"""
import json
import logging
import weaviate
from typing import Dict, List, Any, Optional, Tuple
from .product_search import (
    bm25_search_products, 
    bm25_search_with_filters,
    vector_search_products,
    vector_search_with_filters,
    rrf_search_products,
    get_products_by_asins
)
from .review_retriever import (
    get_top_reviews, 
    get_review_summary,
    search_reviews_for_experience,
    search_reviews_by_aspect_bm25,
    enhanced_bm25_search_reviews,
    select_high_value_reviews
)
from .context_generator import combine_context, build_compact_context, estimate_token_count
from .evidence_compressor import EvidenceCompressor
from ..utils.timing import LatencyTracker

# Import the NEW LLM-based query router
from .query_router_llm import (
    detect_query_type, detect_query_type_with_confidence,
    is_greeting, is_thank_you, is_goodbye, is_non_product_query,
    route_query, initialize_router, get_router, LLMQueryRouter,
    classify_query_with_context  # New: full context-aware classification
)
# Keep backward compatibility imports
from .query_router import detect_aspect, get_review_search_query, extract_price_range, extract_rating_threshold
from .constants import FAQ_RESPONSES

# Import custom exceptions for better error handling
# Support both package-relative and direct imports
try:
    from ..exceptions import (
        RAGSystemError,
        SearchError,
        LLMConnectionError,
        LLMResponseError,
        LLMRateLimitError,
        QueryProcessingError,
        ValidationError,
        NoResultsError,
        create_error_response
    )
except ImportError:
    # Direct import when rag is imported directly (not as part of src package)
    from exceptions import (
        RAGSystemError,
        SearchError,
        LLMConnectionError,
        LLMResponseError,
        LLMRateLimitError,
        QueryProcessingError,
        ValidationError,
        NoResultsError,
        create_error_response
    )

# Module logger
logger = logging.getLogger(__name__)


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
        use_llm: bool = True,
        search_method: str = 'rrf'  # 'bm25', 'vector', or 'rrf'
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
            search_method: Search method to use ('bm25', 'vector', 'rrf')
        """
        self.client = client
        self.max_products = max_products
        self.max_reviews_per_product = max_reviews_per_product
        self.max_context_tokens = max_context_tokens
        self.min_rating_default = min_rating_default
        self.search_limit = search_limit
        self.use_compact_mode = use_compact_mode
        self.use_llm = use_llm
        self.search_method = search_method.lower()  # 'bm25', 'vector', or 'rrf'
        
        # Initialize LLM client if needed
        self.llm_client = llm_client
        if self.use_llm and self.llm_client is None:
            try:
                from ..llm import create_llm_client
            except ImportError:
                from llm import create_llm_client
            from config.config import LLM_CONFIG
            try:
                self.llm_client = create_llm_client(LLM_CONFIG)
                logger.info("LLM client initialized successfully")
            except Exception as e:
                logger.warning(f"Could not initialize LLM client: {e}")
                logger.info("Falling back to non-LLM mode")
                self.use_llm = False
        
        # Initialize LLM-based query router
        if self.llm_client:
            initialize_router(self.llm_client)
            logger.info("LLM Query Router initialized")
        
        # FAQ responses (from centralized constants)
        self.faq_responses = FAQ_RESPONSES
        
        # Current conversation history (set per-query)
        self._current_history: List[Dict[str, Any]] = []
        
        # Evidence compressor (Phase 2 upgrade)
        from config.config import EVIDENCE_CONFIG, GENERATION_CONFIG
        self._evidence_config = EVIDENCE_CONFIG
        self._generation_config = GENERATION_CONFIG
        if EVIDENCE_CONFIG.get('compression_enabled', False):
            self.evidence_compressor = EvidenceCompressor(
                similarity_threshold=EVIDENCE_CONFIG.get('similarity_threshold', 0.55),
                max_tokens=EVIDENCE_CONFIG.get('max_context_tokens', 400),
                max_review_chars=EVIDENCE_CONFIG.get('max_review_chars', 250),
            )
        else:
            self.evidence_compressor = None
    
    def _build_conversation_messages(
        self,
        system_prompt: str,
        user_prompt: str,
        max_history_turns: int = 3
    ) -> List[Dict[str, str]]:
        """
        Build message list including conversation history for LLM.
        
        Args:
            system_prompt: System prompt to guide LLM behavior
            user_prompt: Current user prompt with context
            max_history_turns: Maximum number of history turns to include
            
        Returns:
            List of messages for LLM API
        """
        messages = [{"role": "system", "content": system_prompt}]
        
        # Add recent conversation history (summarized)
        if self._current_history:
            recent_history = self._current_history[-max_history_turns:]
            
            for turn in recent_history:
                # Add user message
                messages.append({
                    "role": "user",
                    "content": turn['query']
                })
                
                # Add assistant response (summarized to save tokens)
                response_text = turn['response'].get('response', '')
                # Truncate long responses
                if len(response_text) > 300:
                    response_text = response_text[:300] + "..."
                
                messages.append({
                    "role": "assistant",
                    "content": response_text
                })
        
        # Add current user prompt
        messages.append({"role": "user", "content": user_prompt})
        
        return messages
    
    def _get_faq_response_with_llm(self, query: str) -> Dict[str, Any]:
        """
        Generate FAQ response using LLM.
        
        Args:
            query: User query
            
        Returns:
            Dictionary with LLM-generated response and metadata
        """
        try:
            from ..llm.prompt_templates import create_faq_prompt
        except ImportError:
            from llm.prompt_templates import create_faq_prompt
        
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
            logger.warning(f"LLM FAQ generation failed: {e}, falling back to keyword matching")
            return {
                'content': self._get_faq_response_keyword(query),
                'tokens_used': 0,
                'model': 'fallback'
            }
    
    def _get_faq_response_keyword(self, query: str) -> str:
        """
        Get FAQ response based on keyword matching (fallback).
        
        Enhanced to support 20+ FAQ categories with comprehensive keyword matching.
        
        Args:
            query: User query
            
        Returns:
            FAQ response string
        """
        query_lower = query.lower()
        
        # Define keyword mappings to FAQ categories
        # Order matters - more specific matches first
        faq_keyword_mappings = [
            # Order-related (specific first)
            (['cancel order', 'cancel my order', 'cancellation'], 'cancel_order'),
            (['order status', 'order update', 'order progress', 'status of my order', 'where is my order'], 'order_status'),
            (['missing order', 'lost order', 'never received', 'not delivered', 'where is my package', 'never arrived', 'didn\'t arrive'], 'missing_order'),
            (['track', 'tracking'], 'track'),
            
            # Returns & Refunds (specific first)
            (['exchange', 'swap', 'change size', 'different size'], 'exchange'),
            (['refund status', 'refund process', 'money back', 'when will i get my refund'], 'refund'),
            (['return', 'send back', 'return policy'], 'return'),
            
            # Shipping (specific first)
            (['international ship', 'ship internationally', 'overseas', 'ship abroad'], 'international_shipping'),
            (['delivery', 'when will it arrive', 'delivery date', 'arrive'], 'delivery'),
            (['ship', 'shipping', 'shipping cost', 'shipping time'], 'shipping'),
            
            # Payment (specific first)
            (['promo code', 'discount code', 'coupon', 'promo'], 'promo_code'),
            (['gift card', 'gift code', 'redeem gift', 'gift card balance'], 'gift_card'),
            (['payment failed', 'payment declined', 'card declined', 'payment problem', 'was declined'], 'payment_problem'),
            (['payment secure', 'is it secure', 'secure payment', 'safe to pay'], 'security'),
            (['payment', 'pay', 'credit card', 'debit card', 'paypal', 'payment method'], 'payment'),
            
            # Account (specific first)
            (['delete account', 'close account', 'deactivate account', 'delete my account', 'close my account'], 'delete_account'),
            (['password', 'forgot password', 'reset password', 'change password'], 'password'),
            (['account', 'my account', 'login', 'sign in', 'profile'], 'account'),
            
            # Product-related
            (['size guide', 'size chart', 'sizing', 'how to measure', 'what size'], 'size_guide'),
            (['care', 'clean', 'wash', 'maintenance', 'how to clean'], 'care'),
            (['authentic', 'genuine', 'real', 'fake', 'counterfeit'], 'authenticity'),
            (['warranty', 'guarantee', 'covered', 'warranty claim'], 'warranty'),
            
            # Gift & Special
            (['gift wrap', 'gift option', 'send as gift', 'gift receipt', 'gift message', 'as a gift'], 'gift'),
            (['subscription', 'subscribe', 'auto-delivery', 'recurring'], 'subscription'),
            
            # Security
            (['fraud', 'scam', 'suspicious', 'unauthorized', 'hacked', 'phishing'], 'fraud'),
            (['security', 'secure', 'privacy', 'safe', 'protect'], 'security'),
            
            # Support
            (['feedback', 'leave feedback', 'write review', 'leave a review'], 'feedback'),
            (['contact', 'support', 'customer service', 'speak to someone', 'call'], 'contact'),
        ]
        
        # Check each mapping in order
        for keywords, faq_key in faq_keyword_mappings:
            for keyword in keywords:
                if keyword in query_lower:
                    if faq_key in self.faq_responses:
                        return self.faq_responses[faq_key]
                    break
        
        # Default general help response
        return self.faq_responses.get('general', 
            "I'm here to help! You can ask me about products, returns, shipping, "
            "order tracking, payment methods, warranties, or contact information."
        )
    
    def _get_greeting_prefix(self, secondary_intent: Optional[str]) -> str:
        """
        Get a greeting/thanks prefix for multi-intent queries.
        
        Args:
            secondary_intent: 'greeting', 'thanks', 'goodbye', or None
            
        Returns:
            Prefix string to prepend to response, or empty string
        """
        import random
        
        if secondary_intent == 'greeting':
            greetings = [
                "Hello! ",
                "Hi there! ",
                "Hey! ",
                "Hi! 👋 ",
                "Hello! 😊 ",
            ]
            return random.choice(greetings)
        
        elif secondary_intent == 'thanks':
            thanks_responses = [
                "You're welcome! ",
                "Happy to help! ",
                "My pleasure! ",
                "Glad I could assist! ",
                "No problem! ",
            ]
            return random.choice(thanks_responses)
        
        elif secondary_intent == 'goodbye':
            # Goodbye with continuation is rare, but handle it
            return "Sure thing, and take care! "
        
        return ""  # No secondary intent
    
    def _get_chitchat_response(self, query: str) -> Dict[str, Any]:
        """
        Handle chitchat/non-product queries.
        
        Args:
            query: User query
            
        Returns:
            Response dictionary
        """
        query_lower = query.lower()
        
        # Bot identity questions
        if any(x in query_lower for x in ['who are you', 'what are you', 'are you a bot', 'are you real', 'are you human']):
            response = "I'm your AI shopping assistant for Amazon Clothing, Shoes & Jewelry! I can help you find products, compare options, read reviews, and answer shopping questions. What can I help you find today? 🛒"
        
        elif any(x in query_lower for x in ['what can you do', 'how do you work', 'help me', 'what do you do']):
            response = "I can help you:\n• Find products (e.g., 'comfortable running shoes under $80')\n• Compare items (e.g., 'Nike vs Adidas')\n• Read customer reviews\n• Answer FAQs about returns, shipping, etc.\n\nJust tell me what you're looking for!"
        
        elif any(x in query_lower for x in ['ok', 'okay', 'sure', 'alright', 'got it', 'i see', 'understood']):
            response = "Great! Let me know if you need help finding anything. 😊"
        
        elif any(x in query_lower for x in ['cool', 'nice', 'great', 'awesome', 'perfect', 'wonderful']):
            response = "Glad I could help! Anything else you'd like to explore?"
        
        elif any(x in query_lower for x in ['yes', 'yeah', 'yep', 'yup']):
            response = "Great! What would you like to know more about?"
        
        elif any(x in query_lower for x in ['no', 'nope', 'not really', 'nothing']):
            response = "No problem! Feel free to ask whenever you need help finding products. 👋"
        
        else:
            response = "I'm here to help you shop! Try asking me to find products, compare items, or answer questions about shipping and returns. What are you looking for today?"
        
        return {
            'type': 'chitchat',
            'response': response,
            'products': [],
            'context': '',
            'query_info': {'original_query': query},
            'tokens_used': 0
        }
    
    def _get_clarification_response(self, query: str) -> Dict[str, Any]:
        """
        Handle ambiguous queries by asking for clarification.
        
        Args:
            query: User query
            
        Returns:
            Response dictionary
        """
        response = f"I'm not quite sure what you're looking for. Could you tell me more?\n\nFor example:\n• 'Find comfortable running shoes under $80'\n• 'What's the return policy?'\n• 'Compare Nike vs Adidas'\n\nHow can I help you today?"
        
        return {
            'type': 'clarification',
            'response': response,
            'products': [],
            'context': '',
            'query_info': {'original_query': query},
            'tokens_used': 0
        }
    
    def _get_out_of_scope_response(self, query: str) -> Dict[str, Any]:
        """
        Handle out-of-scope product queries (products not in Clothing/Shoes/Jewelry).
        
        Args:
            query: User query
            
        Returns:
            Response dictionary with store scope information
        """
        response = self.faq_responses.get('out_of_scope', (
            "🏪 **Store Specialization**\n\n"
            "I'm your shopping assistant for **Clothing, Shoes & Jewelry**!\n\n"
            "Unfortunately, I can't help with that product category. "
            "But I'd love to help you find:\n\n"
            "• 👗 **Clothing & Apparel** - Dresses, shirts, pants, jackets, activewear\n"
            "• 👟 **Footwear** - Sneakers, boots, sandals, heels, athletic shoes\n"
            "• 💎 **Jewelry & Accessories** - Necklaces, rings, watches, bags, belts\n\n"
            "Is there anything in fashion or accessories I can help you find today?"
        ))
        
        return {
            'type': 'out_of_scope',
            'response': response,
            'products': [],
            'context': '',
            'query_info': {'original_query': query},
            'tokens_used': 0
        }
    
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
        try:
            from ..llm.prompt_templates import (
                create_product_search_prompt, create_creative_prompt,
                create_structured_product_prompt
            )
        except ImportError:
            from llm.prompt_templates import (
                create_product_search_prompt, create_creative_prompt,
                create_structured_product_prompt
            )
        
        use_structured = self._generation_config.get('structured_output_enabled', False)
        
        # Choose appropriate prompt template
        if 'creat' in query.lower() or 'look' in query.lower() or 'outfit' in query.lower() or 'style' in query.lower():
            system_prompt, user_prompt = create_creative_prompt(query, products, reviews_by_product, max_products=self.max_products)
            temperature = 0.8  # Higher temperature for creative responses
            use_structured = False  # Creative queries don't benefit from structured output
        elif use_structured:
            system_prompt, user_prompt = create_structured_product_prompt(
                query, products, reviews_by_product, max_products=self.max_products
            )
            temperature = 0.3  # Lower temperature for structured output
        else:
            system_prompt, user_prompt = create_product_search_prompt(query, products, reviews_by_product, max_products=self.max_products)
            temperature = 0.5  # Moderate temperature for product search
        
        try:
            # Use conversation history for context-aware responses
            if self._current_history:
                messages = self._build_conversation_messages(system_prompt, user_prompt)
                llm_response = self.llm_client.generate_with_messages(
                    messages=messages,
                    temperature=temperature,
                    max_tokens=600 if use_structured else 500
                )
            else:
                llm_response = self.llm_client.generate_response(
                    prompt=user_prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=600 if use_structured else 500
                )
            
            content = llm_response['content']
            
            # Parse structured JSON response if enabled
            if use_structured:
                content = self._extract_answer_from_structured(content)
            
            return {
                'content': content,
                'tokens_used': llm_response['usage']['total_tokens'],
                'model': llm_response['model']
            }
        except Exception as e:
            logger.warning(f"LLM product response generation failed: {e}, using fallback")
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
    
    def _extract_answer_from_structured(self, raw_content: str) -> str:
        """
        Parse a structured JSON response from the LLM and extract the
        human-readable answer text.  Falls back to the raw content if
        parsing fails.
        """
        try:
            data = json.loads(raw_content)
            answer = data.get('answer', '')
            if answer:
                return answer
            # Fallback — return raw if no 'answer' key
            return raw_content
        except (json.JSONDecodeError, TypeError):
            # LLM may have returned plain text despite the prompt
            logger.debug("Structured output parsing failed, using raw content")
            return raw_content
    
    def process_query(
        self, 
        user_query: str,
        conversation_history: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Process user query through complete RAG pipeline with LLM.
        
        Args:
            user_query: Natural language query from user
            conversation_history: Optional list of previous conversation turns
                                  Each turn has 'query' and 'response' keys
            
        Returns:
            Response dictionary with LLM-generated response, context, products, and metadata
        """
        # Store history for use in LLM generation
        self._current_history = conversation_history or []
        logger.info(f"Processing query: '{user_query[:100]}{'...' if len(user_query) > 100 else ''}'")
        
        # Latency tracking for the full pipeline
        tracker = LatencyTracker()
        
        # Get CONTEXT-AWARE query classification (handles multi-intent)
        with tracker.track("classification"):
            classification = classify_query_with_context(user_query, conversation_history)
        query_type = classification['query_type']
        confidence = classification['confidence']
        secondary_intent = classification.get('secondary_intent')  # For multi-intent queries
        classification_method = classification.get('method', 'unknown')  # Track rule-based vs llm
        
        logger.info(f"Query type: {query_type} (confidence: {confidence:.2f}), secondary: {secondary_intent}, method: {classification_method}")
        
        # Handle PURE greetings (no other intent)
        if query_type == 'greeting' and secondary_intent is None:
            logger.debug("Query classified as pure greeting")
            return {
                'type': 'greeting',
                'response': "Hello! I'm your Amazon shopping assistant. I can help you find products, answer questions about returns, shipping, and more. What are you looking for today?",
                'products': [],
                'context': '',
                'query_info': {'original_query': user_query},
                'tokens_used': 0,
                'classification_method': classification_method
            }
        
        # Handle PURE thank you (no other intent)
        if query_type == 'thanks' and secondary_intent is None:
            logger.debug("Query classified as pure thank_you")
            return {
                'type': 'thank_you',
                'response': "You're welcome! Feel free to ask if you need anything else.",
                'products': [],
                'context': '',
                'query_info': {'original_query': user_query},
                'tokens_used': 0,
                'classification_method': classification_method
            }
        
        # Handle PURE goodbye (no other intent)
        if query_type == 'goodbye' and secondary_intent is None:
            logger.debug("Query classified as pure goodbye")
            import random
            goodbye_responses = [
                "Goodbye! Happy shopping! 🛍️",
                "See you next time! Feel free to come back anytime.",
                "Take care! Hope I was helpful today.",
                "Bye! Don't hesitate to return if you need more help.",
            ]
            return {
                'type': 'goodbye',
                'response': random.choice(goodbye_responses),
                'products': [],
                'context': '',
                'query_info': {'original_query': user_query},
                'tokens_used': 0,
                'classification_method': classification_method
            }
        
        # Prepare greeting prefix for multi-intent queries (e.g., "Hi! Find shoes")
        greeting_prefix = self._get_greeting_prefix(secondary_intent)
        
        # Determine the best search query to use
        # Priority: 1) resolved_query (for follow-ups), 2) search_terms (extracted), 3) original query
        if classification.get('refers_to_previous') and classification.get('resolved_query'):
            resolved_query = classification['resolved_query']
            logger.info(f"Follow-up detected: '{user_query}' → resolved to: '{resolved_query}'")
            search_query = resolved_query
        elif classification.get('search_terms') and classification['search_terms'] != user_query:
            # Use extracted clean search terms (removes conversational fluff)
            search_query = classification['search_terms']
            logger.info(f"Search terms extracted: '{user_query[:50]}...' → '{search_query}'")
        else:
            search_query = user_query
        
        if classification.get('continuation_context'):
            logger.debug(f"Continuation context: {classification['continuation_context']}")
        
        # Handle chitchat (non-product conversations)
        if query_type == 'chitchat':
            logger.debug("Query classified as chitchat")
            response = self._get_chitchat_response(user_query)
            if greeting_prefix:
                response['response'] = greeting_prefix + response['response']
            return response
        
        # Handle out-of-scope product requests (electronics, tech, furniture, etc.)
        if query_type == 'out_of_scope':
            logger.debug("Query classified as out_of_scope (product not in Clothing/Shoes/Jewelry)")
            response = self._get_out_of_scope_response(user_query)
            response['classification_method'] = classification.get('classification_method', 'unknown')
            if greeting_prefix:
                response['response'] = greeting_prefix + response['response']
            return response
        
        # Handle ambiguous queries (low confidence)
        if query_type == 'ambiguous':
            logger.debug(f"Query classified as ambiguous (confidence: {confidence:.2f})")
            response = self._get_clarification_response(user_query)
            if greeting_prefix:
                response['response'] = greeting_prefix + response['response']
            return response
        
        # Use classification result as params (includes continuation_context)
        params = classification
        params['search_query'] = search_query  # May be resolved from context
        params['original_query'] = user_query
        params['greeting_prefix'] = greeting_prefix  # Pass for use in response generation
        logger.info(f"Query routed: type={query_type}, refers_to_previous={classification.get('refers_to_previous', False)}, secondary={secondary_intent}")
        
        # Handle follow_up queries (treat as product search with resolved query)
        if query_type == 'follow_up':
            logger.info(f"Follow-up query detected, using resolved query for search")
            query_type = 'product'  # Treat follow-ups as product searches
        
        # Handle FAQ queries
        if query_type == 'faq':
            if self.use_llm:
                faq_result = self._get_faq_response_with_llm(user_query)
                response_text = faq_result['content']
                if greeting_prefix:
                    response_text = greeting_prefix + response_text
                return {
                    'type': 'faq',
                    'response': response_text,
                    'products': [],
                    'context': '',
                    'query_info': params,
                    'tokens_used': faq_result['tokens_used'],
                    'model': faq_result.get('model', 'unknown')
                }
            else:
                faq_response = self._get_faq_response_keyword(user_query)
                if greeting_prefix:
                    faq_response = greeting_prefix + faq_response
                return {
                    'type': 'faq',
                    'response': faq_response,
                    'products': [],
                    'context': '',
                    'query_info': params,
                    'tokens_used': 0
                }
        
        # ================================================================
        # Handle review quality queries (helpful_vote based) - NEW
        # ================================================================
        if query_type == 'review_quality':
            return self._process_review_quality_query(search_query, params)
        
        # ================================================================
        # Handle recency queries (timestamp based) - NEW
        # ================================================================
        if query_type == 'recency':
            return self._process_recency_query(search_query, params)
        
        # ================================================================
        # Handle experience queries with REVIEW-FIRST flow
        # (Reviews have no vectorization, use BM25 keyword search)
        # Covers: comfort, fit, durability, quality, sizing, material, etc.
        # ================================================================
        if query_type == 'experience':
            return self._process_experience_query(search_query, query_type, params)
        
        # ================================================================
        # Handle comparison queries
        # ================================================================
        if query_type == 'comparison':
            return self._process_comparison_query(search_query, params)
        
        # Handle product search queries (use search_query which may be context-resolved)
        # Extract filters from continuation_context if available
        continuation = params.get('continuation_context', {})
        price_range = continuation.get('price_range', {})
        
        min_price = price_range.get('min') if price_range else None
        max_price = price_range.get('max') if price_range else None
        
        # NEW: If no price from context, parse from original user query
        if min_price is None and max_price is None:
            parsed_min, parsed_max = extract_price_range(user_query)
            min_price = parsed_min
            max_price = parsed_max
            if min_price or max_price:
                logger.info(f"Extracted price filter from query: min={min_price}, max={max_price}")
        
        min_rating = self.min_rating_default
        
        # NEW: Also check for rating filter in query
        query_rating = extract_rating_threshold(user_query)
        if query_rating:
            min_rating = max(min_rating, query_rating)
            logger.info(f"Extracted rating filter from query: min_rating={min_rating}")
        # NOTE: Don't use product_category from LLM classification as a filter
        # The LLM puts product type (e.g., "shoes") there, but the database 
        # uses broader categories like "AMAZON FASHION". Using it would cause
        # searches to return 0 results.
        category = None  # Don't filter by category from LLM
        
        # Use search_query for actual searching
        search_keywords = search_query
        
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
            # Choose search method based on configuration
            with tracker.track("product_search"):
                if self.search_method == 'rrf':
                    # Use Reciprocal Rank Fusion (BM25 + Vector)
                    from config.config import SEARCH_CONFIG
                    products = rrf_search_products(
                        self.client,
                        query=search_keywords,
                        min_price=min_price,
                        max_price=max_price,
                        min_rating=min_rating,
                        category=category,
                        k=SEARCH_CONFIG.get('rrf_k', 60),
                        fetch_limit=SEARCH_CONFIG.get('rrf_fetch_limit', 100),
                        final_limit=self.search_limit,
                        rerank=SEARCH_CONFIG.get('rerank_enabled', False),
                        rerank_model=SEARCH_CONFIG.get('rerank_model'),
                        rerank_candidates=SEARCH_CONFIG.get('rerank_candidates', 20),
                    )
                elif self.search_method == 'vector':
                    # Use pure vector semantic search
                    if min_price or max_price or min_rating or category:
                        products = vector_search_with_filters(
                            self.client,
                            query=search_keywords,
                            min_price=min_price,
                            max_price=max_price,
                            min_rating=min_rating,
                            category=category,
                            limit=self.search_limit
                        )
                    else:
                        products = vector_search_products(
                            self.client,
                            query=search_keywords,
                            limit=self.search_limit
                        )
                else:  # Default to BM25
                    # Use BM25 keyword search
                    if min_price or max_price or min_rating or category:
                        products = bm25_search_with_filters(
                            self.client,
                            query=search_keywords,
                            min_price=min_price,
                            max_price=max_price,
                            min_rating=min_rating,
                            category=category,
                            limit=self.search_limit
                        )
                    else:
                        products = bm25_search_products(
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
            
            # Retrieve reviews for top products (with scoring & compression)
            reviews_by_product = {}
            compression_stats = None
            with tracker.track("review_retrieval"):
                for product in products[:self.max_products]:
                    parent_asin = product['parent_asin']
                    raw_reviews = get_top_reviews(
                        self.client,
                        parent_asin=parent_asin,
                        limit=self.max_reviews_per_product * 2,  # fetch extra for scoring
                        verified_only=True
                    )
                    # Apply composite scoring to pick highest-value reviews
                    scored = select_high_value_reviews(
                        raw_reviews, query=search_keywords,
                        max_reviews=self.max_reviews_per_product
                    )
                    reviews_by_product[parent_asin] = scored
            
            # Evidence compression (dedup, trim, detect contradictions)
            if self.evidence_compressor:
                with tracker.track("evidence_compression"):
                    all_reviews = [r for revs in reviews_by_product.values() for r in revs]
                    comp_result = self.evidence_compressor.compress(all_reviews, query=search_keywords)
                    compression_stats = comp_result['stats']
                    # Rebuild per-product map from compressed list
                    compressed_by_product: Dict[str, List] = {}
                    for r in comp_result['reviews']:
                        asin = r.get('parent_asin')
                        if asin:
                            compressed_by_product.setdefault(asin, []).append(r)
                    reviews_by_product = compressed_by_product
            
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
            with tracker.track("llm_generation"):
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
            
            # No-answer policy: if insufficient evidence, decline gracefully
            if self._generation_config.get('no_answer_policy_enabled', False):
                total_reviews = sum(len(v) for v in reviews_by_product.values())
                min_evidence = self._generation_config.get('min_evidence_count', 2)
                if total_reviews < min_evidence:
                    response_text = (
                        "I found some products but don't have enough customer reviews to give "
                        "a confident answer. You may want to check the product pages directly "
                        "for the latest reviews."
                    )
            
            # Prepend greeting prefix for multi-intent queries
            greeting_prefix = params.get('greeting_prefix', '')
            if greeting_prefix:
                response_text = greeting_prefix + response_text
            
            token_count = estimate_token_count(context)
            latency = tracker.summary()
            
            result = {
                'type': 'product_search',
                'response': response_text,
                'products': products,  # Return ALL products for pagination
                'displayed_products': products[:self.max_products],  # Products shown in LLM response
                'reviews_by_product': reviews_by_product,
                'context': context,
                'token_count': token_count,
                'total_results': len(products),
                'query_info': params,
                'tokens_used': tokens_used,
                'model': model_used,
                'latency_ms': latency,
            }
            if compression_stats:
                result['compression_stats'] = compression_stats
            return result
            
        except Exception as e:
            return {
                'type': 'error',
                'response': f"An error occurred while searching: {str(e)}",
                'products': [],
                'context': '',
                'query_info': params,
                'tokens_used': 0
            }
    
    def _process_experience_query(
        self,
        user_query: str,
        query_type: str,
        params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Process experience queries using REVIEW-FIRST flow.
        
        This flow handles all product attribute questions from reviews:
        - Comfort, fit, sizing, durability, quality, material, style, etc.
        
        Steps:
        1. Search reviews using BM25 (reviews have no vectorization!)
        2. Extract unique product ASINs from matching reviews
        3. Fetch product details for those ASINs
        4. Generate response with reviews as primary context
        
        Args:
            user_query: Original user query
            query_type: 'experience' (covers all attribute questions)
            params: Parsed query parameters
            
        Returns:
            Response dictionary with reviews, products, and LLM response
        """
        logger.info(f"Processing {query_type} query with review-first flow: '{user_query[:50]}'")
        
        try:
            detected_aspect = params.get('detected_aspect')
            search_keywords = params.get('search_keywords', user_query)
            
            # Step 1: Search reviews with BM25
            # Use aspect-specific search if a specific aspect is detected
            if detected_aspect:
                # Use aspect-specific BM25 search
                reviews, unique_asins = search_reviews_by_aspect_bm25(
                    client=self.client,
                    aspect=detected_aspect,
                    additional_query=search_keywords,
                    limit=15,
                    min_rating=params.get('min_rating')
                )
            else:
                # Use general experience search
                reviews, unique_asins = search_reviews_for_experience(
                    client=self.client,
                    query=search_keywords,
                    limit=15,
                    min_rating=params.get('min_rating')
                )
            
            logger.info(f"Review search found {len(reviews)} reviews from {len(unique_asins)} products")
            
            # Step 2: If no reviews found, fall back to product search
            if not reviews:
                logger.info("No reviews found, falling back to product search")
                return self._fallback_to_product_search(user_query, params)
            
            # Step 3: Fetch product details for matching ASINs
            products = get_products_by_asins(
                client=self.client,
                parent_asins=unique_asins[:self.max_products + 2]  # Fetch a few extra
            )
            
            # If no products found (orphan reviews), fall back
            if not products:
                logger.warning("Reviews found but no matching products, falling back")
                return self._fallback_to_product_search(user_query, params)
            
            # Step 4: Organize reviews by product (with composite scoring)
            reviews_by_product = {}
            for review in reviews:
                asin = review.get('parent_asin')
                if asin not in reviews_by_product:
                    reviews_by_product[asin] = []
                reviews_by_product[asin].append(review)
            # Apply composite scoring per product
            for asin in reviews_by_product:
                reviews_by_product[asin] = select_high_value_reviews(
                    reviews_by_product[asin],
                    query=search_keywords,
                    max_reviews=self.max_reviews_per_product
                )
            
            # Evidence compression
            compression_stats = None
            if self.evidence_compressor:
                all_reviews = [r for revs in reviews_by_product.values() for r in revs]
                comp_result = self.evidence_compressor.compress(all_reviews, query=search_keywords)
                compression_stats = comp_result['stats']
                compressed_by_product: Dict[str, List] = {}
                for r in comp_result['reviews']:
                    a = r.get('parent_asin')
                    if a:
                        compressed_by_product.setdefault(a, []).append(r)
                reviews_by_product = compressed_by_product
            
            # Step 5: Generate context (review-focused)
            context = self._build_experience_context(
                query_type=query_type,
                detected_aspect=detected_aspect,
                products=products[:self.max_products],
                reviews_by_product=reviews_by_product,
                total_reviews=len(reviews)
            )
            
            # Step 6: Generate LLM response
            if self.use_llm:
                llm_result = self._generate_experience_response_with_llm(
                    user_query=user_query,
                    query_type=query_type,
                    detected_aspect=detected_aspect,
                    products=products[:self.max_products],
                    reviews=reviews[:10],  # Top 10 most relevant
                    reviews_by_product=reviews_by_product
                )
                response_text = llm_result['content']
                tokens_used = llm_result['tokens_used']
                model_used = llm_result.get('model', 'unknown')
            else:
                response_text = self._format_experience_fallback(
                    query_type, detected_aspect, products, reviews_by_product
                )
                tokens_used = 0
                model_used = 'none'
            
            # Prepend greeting prefix for multi-intent queries
            greeting_prefix = params.get('greeting_prefix', '')
            if greeting_prefix:
                response_text = greeting_prefix + response_text
            
            result = {
                'type': f'{query_type}_search',
                'response': response_text,
                'products': products[:self.max_products],
                'reviews': reviews[:10],
                'reviews_by_product': reviews_by_product,
                'context': context,
                'token_count': estimate_token_count(context),
                'total_reviews_found': len(reviews),
                'unique_products_found': len(unique_asins),
                'detected_aspect': detected_aspect,
                'query_info': params,
                'tokens_used': tokens_used,
                'model': model_used
            }
            if compression_stats:
                result['compression_stats'] = compression_stats
            return result
            
        except Exception as e:
            logger.error(f"Experience query processing failed: {e}")
            return {
                'type': 'error',
                'response': f"An error occurred while searching customer reviews: {str(e)}",
                'products': [],
                'context': '',
                'query_info': params,
                'tokens_used': 0
            }
    
    def _fallback_to_product_search(
        self,
        user_query: str,
        params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Fall back to product-first search when review search fails.
        """
        search_keywords = params.get('search_keywords', user_query)
        
        products = rrf_search_products(
            self.client,
            query=search_keywords,
            min_price=params.get('min_price'),
            max_price=params.get('max_price'),
            min_rating=params.get('min_rating', self.min_rating_default),
            final_limit=self.search_limit
        )
        
        if not products:
            return {
                'type': 'no_results',
                'response': f"I couldn't find any products or reviews matching your query. Try different search terms.",
                'products': [],
                'context': '',
                'query_info': params,
                'tokens_used': 0
            }
        
        # Get reviews for products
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
        
        context = combine_context(
            products=products[:self.max_products],
            reviews_by_product=reviews_by_product,
            max_products=self.max_products,
            max_reviews_per_product=self.max_reviews_per_product
        )
        
        return {
            'type': 'product_search',
            'response': f"Found {len(products)} products that might help answer your question:",
            'products': products[:self.max_products],
            'reviews_by_product': reviews_by_product,
            'context': context,
            'query_info': params,
            'tokens_used': 0
        }
    
    def _process_comparison_query(
        self,
        user_query: str,
        params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Process product comparison queries.
        
        This flow:
        1. Extract comparison items from query
        2. Search for matching products
        3. Fetch reviews for each product
        4. Generate comparison response with LLM
        
        Args:
            user_query: Original user query
            params: Parsed query parameters
            
        Returns:
            Response dictionary with compared products and LLM response
        """
        logger.info(f"Processing comparison query: '{user_query[:50]}'")
        
        try:
            search_keywords = params.get('search_keywords', user_query)
            
            # Search for products to compare
            from config.config import SEARCH_CONFIG
            products = rrf_search_products(
                self.client,
                query=search_keywords,
                min_price=params.get('min_price'),
                max_price=params.get('max_price'),
                min_rating=params.get('min_rating'),
                k=SEARCH_CONFIG.get('rrf_k', 60),
                fetch_limit=SEARCH_CONFIG.get('rrf_fetch_limit', 100),
                final_limit=6  # Get more products for comparison
            )
            
            if not products or len(products) < 2:
                return {
                    'type': 'no_results',
                    'response': "I couldn't find enough products to compare. Try broadening your search.",
                    'products': products or [],
                    'context': '',
                    'query_info': params,
                    'tokens_used': 0
                }
            
            # Get reviews for each product
            reviews_by_product = {}
            for product in products[:4]:  # Max 4 products for comparison
                parent_asin = product['parent_asin']
                reviews = get_top_reviews(
                    self.client,
                    parent_asin=parent_asin,
                    limit=3,  # Fewer reviews per product for comparison
                    verified_only=True
                )
                reviews_by_product[parent_asin] = reviews
            
            # Generate LLM response
            if self.use_llm:
                llm_result = self._generate_comparison_response_with_llm(
                    user_query=user_query,
                    products=products[:4],
                    reviews_by_product=reviews_by_product
                )
                response_text = llm_result['content']
                tokens_used = llm_result['tokens_used']
                model_used = llm_result.get('model', 'unknown')
            else:
                response_text = self._format_comparison_fallback(products[:4], reviews_by_product)
                tokens_used = 0
                model_used = 'none'
            
            # Prepend greeting prefix for multi-intent queries
            greeting_prefix = params.get('greeting_prefix', '')
            if greeting_prefix:
                response_text = greeting_prefix + response_text
            
            context = self._build_comparison_context(products[:4], reviews_by_product)
            
            return {
                'type': 'comparison',
                'response': response_text,
                'products': products[:4],
                'reviews_by_product': reviews_by_product,
                'context': context,
                'token_count': estimate_token_count(context),
                'query_info': params,
                'tokens_used': tokens_used,
                'model': model_used
            }
            
        except Exception as e:
            logger.error(f"Comparison query processing failed: {e}")
            return {
                'type': 'error',
                'response': f"An error occurred during comparison: {str(e)}",
                'products': [],
                'context': '',
                'query_info': params,
                'tokens_used': 0
            }
    
    # ================================================================
    # NEW: Review Quality Query Handler (helpful_vote based)
    # ================================================================
    def _process_review_quality_query(
        self,
        user_query: str,
        params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Process queries that ask for most helpful/useful reviews.
        
        This flow:
        1. Search reviews using BM25
        2. Sort results by helpful_vote (highest first)
        3. Fetch product details for matching ASINs
        4. Generate response emphasizing review quality
        
        Args:
            user_query: Original user query
            params: Parsed query parameters
            
        Returns:
            Response dictionary with top-rated helpful reviews
        """
        logger.info(f"Processing review quality query: '{user_query[:50]}'")
        
        try:
            search_keywords = params.get('search_keywords', user_query)
            
            # Step 1: Search reviews with BM25
            reviews, unique_asins = search_reviews_for_experience(
                client=self.client,
                query=search_keywords,
                limit=30,  # Fetch more to sort by helpful_vote
                min_rating=params.get('min_rating')
            )
            
            if not reviews:
                return self._fallback_to_product_search(user_query, params)
            
            # Step 2: Sort by helpful_vote (highest first)
            reviews_sorted = sorted(
                reviews,
                key=lambda r: r.get('helpful_vote', 0),
                reverse=True
            )[:15]  # Keep top 15 most helpful
            
            # Recalculate unique ASINs from sorted reviews
            sorted_asins = []
            seen = set()
            for review in reviews_sorted:
                asin = review.get('parent_asin')
                if asin and asin not in seen:
                    sorted_asins.append(asin)
                    seen.add(asin)
            
            # Step 3: Fetch product details
            products = get_products_by_asins(
                client=self.client,
                parent_asins=sorted_asins[:self.max_products + 2]
            )
            
            if not products:
                return self._fallback_to_product_search(user_query, params)
            
            # Step 4: Organize reviews by product
            reviews_by_product = {}
            for review in reviews_sorted:
                asin = review.get('parent_asin')
                if asin not in reviews_by_product:
                    reviews_by_product[asin] = []
                if len(reviews_by_product[asin]) < self.max_reviews_per_product:
                    reviews_by_product[asin].append(review)
            
            # Step 5: Generate context (helpful review focused)
            context = self._build_review_quality_context(
                products=products[:self.max_products],
                reviews_by_product=reviews_by_product,
                total_reviews=len(reviews_sorted)
            )
            
            # Step 6: Generate LLM response
            if self.use_llm:
                llm_result = self._generate_review_quality_response_with_llm(
                    user_query=user_query,
                    products=products[:self.max_products],
                    reviews=reviews_sorted[:10],
                    reviews_by_product=reviews_by_product
                )
                response_text = llm_result['content']
                tokens_used = llm_result['tokens_used']
                model_used = llm_result.get('model', 'unknown')
            else:
                response_text = self._format_review_quality_fallback(
                    products, reviews_sorted[:10], reviews_by_product
                )
                tokens_used = 0
                model_used = 'none'
            
            # Prepend greeting prefix for multi-intent queries
            greeting_prefix = params.get('greeting_prefix', '')
            if greeting_prefix:
                response_text = greeting_prefix + response_text
            
            return {
                'type': 'review_quality_search',
                'response': response_text,
                'products': products[:self.max_products],
                'reviews': reviews_sorted[:10],
                'reviews_by_product': reviews_by_product,
                'context': context,
                'token_count': estimate_token_count(context),
                'total_reviews_found': len(reviews),
                'unique_products_found': len(sorted_asins),
                'query_info': params,
                'tokens_used': tokens_used,
                'model': model_used
            }
            
        except Exception as e:
            logger.error(f"Review quality query processing failed: {e}")
            return {
                'type': 'error',
                'response': f"An error occurred while searching for helpful reviews: {str(e)}",
                'products': [],
                'context': '',
                'query_info': params,
                'tokens_used': 0
            }
    
    # ================================================================
    # NEW: Recency Query Handler (timestamp based)
    # ================================================================
    def _process_recency_query(
        self,
        user_query: str,
        params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Process queries that ask for recent/latest reviews.
        
        This flow:
        1. Search reviews using BM25
        2. Sort results by timestamp (newest first)
        3. Fetch product details for matching ASINs
        4. Generate response emphasizing recency
        
        Args:
            user_query: Original user query
            params: Parsed query parameters
            
        Returns:
            Response dictionary with most recent reviews
        """
        logger.info(f"Processing recency query: '{user_query[:50]}'")
        
        try:
            search_keywords = params.get('search_keywords', user_query)
            
            # Step 1: Search reviews with BM25
            reviews, unique_asins = search_reviews_for_experience(
                client=self.client,
                query=search_keywords,
                limit=30,  # Fetch more to sort by timestamp
                min_rating=params.get('min_rating')
            )
            
            if not reviews:
                return self._fallback_to_product_search(user_query, params)
            
            # Step 2: Sort by timestamp (newest first)
            reviews_sorted = sorted(
                reviews,
                key=lambda r: r.get('timestamp', 0),
                reverse=True
            )[:15]  # Keep top 15 most recent
            
            # Recalculate unique ASINs from sorted reviews
            sorted_asins = []
            seen = set()
            for review in reviews_sorted:
                asin = review.get('parent_asin')
                if asin and asin not in seen:
                    sorted_asins.append(asin)
                    seen.add(asin)
            
            # Step 3: Fetch product details
            products = get_products_by_asins(
                client=self.client,
                parent_asins=sorted_asins[:self.max_products + 2]
            )
            
            if not products:
                return self._fallback_to_product_search(user_query, params)
            
            # Step 4: Organize reviews by product
            reviews_by_product = {}
            for review in reviews_sorted:
                asin = review.get('parent_asin')
                if asin not in reviews_by_product:
                    reviews_by_product[asin] = []
                if len(reviews_by_product[asin]) < self.max_reviews_per_product:
                    reviews_by_product[asin].append(review)
            
            # Step 5: Generate context (recency focused)
            context = self._build_recency_context(
                products=products[:self.max_products],
                reviews_by_product=reviews_by_product,
                total_reviews=len(reviews_sorted)
            )
            
            # Step 6: Generate LLM response
            if self.use_llm:
                llm_result = self._generate_recency_response_with_llm(
                    user_query=user_query,
                    products=products[:self.max_products],
                    reviews=reviews_sorted[:10],
                    reviews_by_product=reviews_by_product
                )
                response_text = llm_result['content']
                tokens_used = llm_result['tokens_used']
                model_used = llm_result.get('model', 'unknown')
            else:
                response_text = self._format_recency_fallback(
                    products, reviews_sorted[:10], reviews_by_product
                )
                tokens_used = 0
                model_used = 'none'
            
            # Prepend greeting prefix for multi-intent queries
            greeting_prefix = params.get('greeting_prefix', '')
            if greeting_prefix:
                response_text = greeting_prefix + response_text
            
            return {
                'type': 'recency_search',
                'response': response_text,
                'products': products[:self.max_products],
                'reviews': reviews_sorted[:10],
                'reviews_by_product': reviews_by_product,
                'context': context,
                'token_count': estimate_token_count(context),
                'total_reviews_found': len(reviews),
                'unique_products_found': len(sorted_asins),
                'query_info': params,
                'tokens_used': tokens_used,
                'model': model_used
            }
            
        except Exception as e:
            logger.error(f"Recency query processing failed: {e}")
            return {
                'type': 'error',
                'response': f"An error occurred while searching for recent reviews: {str(e)}",
                'products': [],
                'context': '',
                'query_info': params,
                'tokens_used': 0
            }
    
    # ================================================================
    # Helper methods for new query types
    # ================================================================
    def _build_review_quality_context(
        self,
        products: List[Dict[str, Any]],
        reviews_by_product: Dict[str, List[Dict[str, Any]]],
        total_reviews: int
    ) -> str:
        """Build context emphasizing review helpfulness."""
        context_parts = [f"=== Most Helpful Reviews ({total_reviews} found) ===\n"]
        
        for product in products:
            asin = product['parent_asin']
            context_parts.append(f"\n📦 {product['title'][:60]}...")
            context_parts.append(f"   Price: ${product['price']:.2f} | Rating: {product['average_rating']:.1f}/5")
            
            reviews = reviews_by_product.get(asin, [])
            for review in reviews[:3]:
                helpful = review.get('helpful_vote', 0)
                rating = review.get('rating', 0)
                text = review.get('text', '')[:150]
                context_parts.append(f"   👍 {helpful} helpful votes | ⭐ {rating}/5")
                context_parts.append(f"   \"{text}...\"")
        
        return "\n".join(context_parts)
    
    def _build_recency_context(
        self,
        products: List[Dict[str, Any]],
        reviews_by_product: Dict[str, List[Dict[str, Any]]],
        total_reviews: int
    ) -> str:
        """Build context emphasizing review recency."""
        from datetime import datetime
        
        context_parts = [f"=== Most Recent Reviews ({total_reviews} found) ===\n"]
        
        for product in products:
            asin = product['parent_asin']
            context_parts.append(f"\n📦 {product['title'][:60]}...")
            context_parts.append(f"   Price: ${product['price']:.2f} | Rating: {product['average_rating']:.1f}/5")
            
            reviews = reviews_by_product.get(asin, [])
            for review in reviews[:3]:
                timestamp = review.get('timestamp', 0)
                if timestamp:
                    date_str = datetime.fromtimestamp(timestamp / 1000).strftime('%Y-%m-%d')
                else:
                    date_str = 'Unknown date'
                rating = review.get('rating', 0)
                text = review.get('text', '')[:150]
                context_parts.append(f"   📅 {date_str} | ⭐ {rating}/5")
                context_parts.append(f"   \"{text}...\"")
        
        return "\n".join(context_parts)
    
    def _generate_review_quality_response_with_llm(
        self,
        user_query: str,
        products: List[Dict[str, Any]],
        reviews: List[Dict[str, Any]],
        reviews_by_product: Dict[str, List[Dict[str, Any]]]
    ) -> Dict[str, Any]:
        """Generate LLM response for review quality queries."""
        try:
            # Build a custom prompt for helpful review focus
            system_prompt = """You are a helpful shopping assistant analyzing the most helpful customer reviews.
Focus on:
- What makes these reviews helpful (detail, specific examples, balanced perspective)
- Key insights from highly-voted reviews
- Common themes across helpful reviews
Be concise but informative."""
            
            reviews_text = []
            for review in reviews[:8]:
                helpful = review.get('helpful_vote', 0)
                rating = review.get('rating', 0)
                text = review.get('text', '')[:200]
                reviews_text.append(f"[{helpful} helpful votes, {rating}★] {text}")
            
            user_prompt = f"""User question: {user_query}

Most Helpful Reviews:
{chr(10).join(reviews_text)}

Based on these highly-rated reviews, provide a summary of what customers find most helpful to know."""
            
            if self._current_history:
                messages = self._build_conversation_messages(system_prompt, user_prompt)
                llm_response = self.llm_client.generate_with_messages(
                    messages=messages,
                    temperature=0.5,
                    max_tokens=500
                )
            else:
                llm_response = self.llm_client.generate_response(
                    prompt=user_prompt,
                    system_prompt=system_prompt,
                    temperature=0.5,
                    max_tokens=500
                )
            
            return {
                'content': llm_response['content'],
                'tokens_used': llm_response['usage']['total_tokens'],
                'model': llm_response['model']
            }
        except Exception as e:
            logger.warning(f"LLM review quality response failed: {e}, using fallback")
            return {
                'content': self._format_review_quality_fallback(products, reviews, reviews_by_product),
                'tokens_used': 0,
                'model': 'fallback'
            }
    
    def _generate_recency_response_with_llm(
        self,
        user_query: str,
        products: List[Dict[str, Any]],
        reviews: List[Dict[str, Any]],
        reviews_by_product: Dict[str, List[Dict[str, Any]]]
    ) -> Dict[str, Any]:
        """Generate LLM response for recency queries."""
        from datetime import datetime
        
        try:
            system_prompt = """You are a helpful shopping assistant analyzing the most recent customer reviews.
Focus on:
- Latest customer feedback and current product status
- Any recent changes or issues mentioned
- Current sentiment and trends
Be concise but informative."""
            
            reviews_text = []
            for review in reviews[:8]:
                timestamp = review.get('timestamp', 0)
                if timestamp:
                    date_str = datetime.fromtimestamp(timestamp / 1000).strftime('%Y-%m-%d')
                else:
                    date_str = 'Recent'
                rating = review.get('rating', 0)
                text = review.get('text', '')[:200]
                reviews_text.append(f"[{date_str}, {rating}★] {text}")
            
            user_prompt = f"""User question: {user_query}

Most Recent Reviews:
{chr(10).join(reviews_text)}

Based on these recent reviews, provide a summary of the latest customer feedback."""
            
            if self._current_history:
                messages = self._build_conversation_messages(system_prompt, user_prompt)
                llm_response = self.llm_client.generate_with_messages(
                    messages=messages,
                    temperature=0.5,
                    max_tokens=500
                )
            else:
                llm_response = self.llm_client.generate_response(
                    prompt=user_prompt,
                    system_prompt=system_prompt,
                    temperature=0.5,
                    max_tokens=500
                )
            
            return {
                'content': llm_response['content'],
                'tokens_used': llm_response['usage']['total_tokens'],
                'model': llm_response['model']
            }
        except Exception as e:
            logger.warning(f"LLM recency response failed: {e}, using fallback")
            return {
                'content': self._format_recency_fallback(products, reviews, reviews_by_product),
                'tokens_used': 0,
                'model': 'fallback'
            }
    
    def _format_review_quality_fallback(
        self,
        products: List[Dict[str, Any]],
        reviews: List[Dict[str, Any]],
        reviews_by_product: Dict[str, List[Dict[str, Any]]]
    ) -> str:
        """Format review quality response without LLM (fallback)."""
        if not reviews:
            return "I couldn't find helpful reviews for this query."
        
        response_parts = ["Here are the most helpful customer reviews:\n"]
        
        for i, review in enumerate(reviews[:5], 1):
            helpful = review.get('helpful_vote', 0)
            rating = review.get('rating', 0)
            text = review.get('text', '')[:100]
            response_parts.append(f"\n{i}. 👍 {helpful} helpful votes | ⭐ {rating}/5")
            response_parts.append(f"   \"{text}...\"")
        
        return "\n".join(response_parts)
    
    def _format_recency_fallback(
        self,
        products: List[Dict[str, Any]],
        reviews: List[Dict[str, Any]],
        reviews_by_product: Dict[str, List[Dict[str, Any]]]
    ) -> str:
        """Format recency response without LLM (fallback)."""
        from datetime import datetime
        
        if not reviews:
            return "I couldn't find recent reviews for this query."
        
        response_parts = ["Here are the most recent customer reviews:\n"]
        
        for i, review in enumerate(reviews[:5], 1):
            timestamp = review.get('timestamp', 0)
            if timestamp:
                date_str = datetime.fromtimestamp(timestamp / 1000).strftime('%Y-%m-%d')
            else:
                date_str = 'Recent'
            rating = review.get('rating', 0)
            text = review.get('text', '')[:100]
            response_parts.append(f"\n{i}. 📅 {date_str} | ⭐ {rating}/5")
            response_parts.append(f"   \"{text}...\"")
        
        return "\n".join(response_parts)

    def _generate_comparison_response_with_llm(
        self,
        user_query: str,
        products: List[Dict[str, Any]],
        reviews_by_product: Dict[str, List[Dict[str, Any]]]
    ) -> Dict[str, Any]:
        """
        Generate LLM response for comparison queries.
        """
        try:
            from ..llm.prompt_templates import create_comparison_prompt
        except ImportError:
            from llm.prompt_templates import create_comparison_prompt
        
        try:
            system_prompt, user_prompt = create_comparison_prompt(
                query=user_query,
                products=products,
                reviews_by_product=reviews_by_product
            )
            
            # Use conversation history for context-aware responses
            if self._current_history:
                messages = self._build_conversation_messages(system_prompt, user_prompt)
                llm_response = self.llm_client.generate_with_messages(
                    messages=messages,
                    temperature=0.5,
                    max_tokens=700
                )
            else:
                llm_response = self.llm_client.generate_response(
                    prompt=user_prompt,
                    system_prompt=system_prompt,
                    temperature=0.5,
                    max_tokens=700
                )
            
            return {
                'content': llm_response['content'],
                'tokens_used': llm_response['usage']['total_tokens'],
                'model': llm_response['model']
            }
        except Exception as e:
            logger.warning(f"LLM comparison response failed: {e}, using fallback")
            return {
                'content': self._format_comparison_fallback(products, reviews_by_product),
                'tokens_used': 0,
                'model': 'fallback'
            }
    
    def _build_comparison_context(
        self,
        products: List[Dict[str, Any]],
        reviews_by_product: Dict[str, List[Dict[str, Any]]]
    ) -> str:
        """Build context string for comparison queries."""
        context_parts = ["=== Product Comparison ===\n"]
        
        for i, product in enumerate(products, 1):
            asin = product['parent_asin']
            context_parts.append(f"\nOption {i}: {product['title'][:60]}...")
            context_parts.append(f"  Price: ${product['price']:.2f}")
            context_parts.append(f"  Rating: {product['average_rating']:.1f}/5 ({product.get('rating_number', 0):,} reviews)")
            
            reviews = reviews_by_product.get(asin, [])
            if reviews:
                context_parts.append(f"  Top Review: \"{reviews[0].get('text', '')[:100]}...\"")
        
        return "\n".join(context_parts)
    
    def _format_comparison_fallback(
        self,
        products: List[Dict[str, Any]],
        reviews_by_product: Dict[str, List[Dict[str, Any]]]
    ) -> str:
        """Format comparison response without LLM (fallback)."""
        if not products:
            return "I couldn't find products to compare."
        
        response_parts = ["Here's a comparison of the products:\n"]
        
        for i, product in enumerate(products, 1):
            response_parts.append(f"\n{i}. {product['title'][:50]}...")
            response_parts.append(f"   Price: ${product['price']:.2f}")
            response_parts.append(f"   Rating: {product['average_rating']:.1f}/5 ({product.get('rating_number', 0):,} reviews)")
            
            reviews = reviews_by_product.get(product['parent_asin'], [])
            if reviews:
                avg_review = sum(r['rating'] for r in reviews) / len(reviews)
                response_parts.append(f"   Review sentiment: {avg_review:.1f}/5")
        
        return "\n".join(response_parts)

    def _build_experience_context(
        self,
        query_type: str,
        detected_aspect: Optional[str],
        products: List[Dict[str, Any]],
        reviews_by_product: Dict[str, List[Dict[str, Any]]],
        total_reviews: int
    ) -> str:
        """
        Build context optimized for experience/aspect queries.
        
        Emphasizes review content over product details.
        """
        context_parts = []
        
        # Header based on query type
        if query_type == 'aspect' and detected_aspect:
            context_parts.append(f"=== Customer Feedback on {detected_aspect.upper()} ===")
            context_parts.append(f"Found {total_reviews} relevant reviews mentioning {detected_aspect}.\n")
        else:
            context_parts.append("=== Customer Experiences ===")
            context_parts.append(f"Found {total_reviews} relevant customer reviews.\n")
        
        # Products with their reviews
        for i, product in enumerate(products, 1):
            asin = product['parent_asin']
            reviews = reviews_by_product.get(asin, [])
            
            context_parts.append(f"\n--- Product {i}: {product['title'][:60]}... ---")
            context_parts.append(f"Price: ${product['price']:.2f} | Rating: {product['average_rating']:.1f}★")
            
            if reviews:
                context_parts.append(f"\nCustomer Reviews ({len(reviews)}):")
                for j, review in enumerate(reviews[:3], 1):
                    rating = review.get('rating', 'N/A')
                    text = review.get('text', '')[:200]
                    if len(review.get('text', '')) > 200:
                        text += "..."
                    verified = " [Verified]" if review.get('verified_purchase') else ""
                    context_parts.append(f"  {j}. ({rating}★{verified}) \"{text}\"")
        
        return "\n".join(context_parts)
    
    def _generate_experience_response_with_llm(
        self,
        user_query: str,
        query_type: str,
        detected_aspect: Optional[str],
        products: List[Dict[str, Any]],
        reviews: List[Dict[str, Any]],
        reviews_by_product: Dict[str, List[Dict[str, Any]]]
    ) -> Dict[str, Any]:
        """
        Generate LLM response for experience/aspect queries.
        """
        try:
            from ..llm.prompt_templates import create_experience_prompt, create_structured_experience_prompt
        except ImportError:
            from llm.prompt_templates import create_experience_prompt, create_structured_experience_prompt
        
        use_structured = self._generation_config.get('structured_output_enabled', False)
        
        try:
            if use_structured:
                system_prompt, user_prompt = create_structured_experience_prompt(
                    query=user_query,
                    query_type=query_type,
                    detected_aspect=detected_aspect,
                    products=products,
                    reviews=reviews,
                    reviews_by_product=reviews_by_product
                )
                temperature = 0.3
            else:
                system_prompt, user_prompt = create_experience_prompt(
                    query=user_query,
                    query_type=query_type,
                    detected_aspect=detected_aspect,
                    products=products,
                    reviews=reviews,
                    reviews_by_product=reviews_by_product
                )
                temperature = 0.5
            
            # Use conversation history for context-aware responses
            if self._current_history:
                messages = self._build_conversation_messages(system_prompt, user_prompt)
                llm_response = self.llm_client.generate_with_messages(
                    messages=messages,
                    temperature=temperature,
                    max_tokens=700 if use_structured else 600
                )
            else:
                llm_response = self.llm_client.generate_response(
                    prompt=user_prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=700 if use_structured else 600
                )
            
            content = llm_response['content']
            if use_structured:
                content = self._extract_answer_from_structured(content)
            
            return {
                'content': content,
                'tokens_used': llm_response['usage']['total_tokens'],
                'model': llm_response['model']
            }
        except Exception as e:
            logger.warning(f"LLM experience response failed: {e}, using fallback")
            return {
                'content': self._format_experience_fallback(
                    query_type, detected_aspect, products, reviews_by_product
                ),
                'tokens_used': 0,
                'model': 'fallback'
            }
    
    def _format_experience_fallback(
        self,
        query_type: str,
        detected_aspect: Optional[str],
        products: List[Dict[str, Any]],
        reviews_by_product: Dict[str, List[Dict[str, Any]]]
    ) -> str:
        """
        Format experience response without LLM (fallback).
        """
        if not products:
            return "I couldn't find relevant customer experiences for your query."
        
        response_parts = []
        
        if query_type == 'aspect' and detected_aspect:
            response_parts.append(f"Here's what customers say about {detected_aspect}:\n")
        else:
            response_parts.append("Based on customer reviews:\n")
        
        for i, product in enumerate(products[:3], 1):
            response_parts.append(f"\n{i}. {product['title'][:50]}...")
            response_parts.append(f"   ${product['price']:.2f} | {product['average_rating']:.1f}★")
            
            reviews = reviews_by_product.get(product['parent_asin'], [])
            if reviews:
                top_review = reviews[0]
                text = top_review['text'][:120]
                if len(top_review['text']) > 120:
                    text += "..."
                response_parts.append(f"   Customer: \"{text}\"")
        
        return "\n".join(response_parts)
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
        
        # FAQ responses (from centralized constants)
        self.faq_responses = FAQ_RESPONSES
    
    def _get_faq_response(self, query: str) -> str:
        """
        Get FAQ response based on query keywords.
        
        Enhanced to support 20+ FAQ categories with comprehensive keyword matching.
        
        Args:
            query: User query
            
        Returns:
            FAQ response string
        """
        query_lower = query.lower()
        
        # Define keyword mappings to FAQ categories
        # Order matters - more specific matches first
        faq_keyword_mappings = [
            # Order-related (specific first)
            (['cancel order', 'cancel my order', 'cancellation'], 'cancel_order'),
            (['order status', 'order update', 'order progress', 'status of my order', 'where is my order'], 'order_status'),
            (['missing order', 'lost order', 'never received', 'not delivered', 'where is my package', 'never arrived', 'didn\'t arrive'], 'missing_order'),
            (['track', 'tracking'], 'track'),
            
            # Returns & Refunds (specific first)
            (['exchange', 'swap', 'change size', 'different size'], 'exchange'),
            (['refund status', 'refund process', 'money back', 'when will i get my refund'], 'refund'),
            (['return', 'send back', 'return policy'], 'return'),
            
            # Shipping (specific first)
            (['international ship', 'ship internationally', 'overseas', 'ship abroad'], 'international_shipping'),
            (['delivery', 'when will it arrive', 'delivery date', 'arrive'], 'delivery'),
            (['ship', 'shipping', 'shipping cost', 'shipping time'], 'shipping'),
            
            # Payment (specific first)
            (['promo code', 'discount code', 'coupon', 'promo'], 'promo_code'),
            (['gift card', 'gift code', 'redeem gift', 'gift card balance'], 'gift_card'),
            (['payment failed', 'payment declined', 'card declined', 'payment problem', 'was declined'], 'payment_problem'),
            (['payment secure', 'is it secure', 'secure payment', 'safe to pay'], 'security'),
            (['payment', 'pay', 'credit card', 'debit card', 'paypal', 'payment method'], 'payment'),
            
            # Account (specific first)
            (['delete account', 'close account', 'deactivate account', 'delete my account', 'close my account'], 'delete_account'),
            (['password', 'forgot password', 'reset password', 'change password'], 'password'),
            (['account', 'my account', 'login', 'sign in', 'profile'], 'account'),
            
            # Product-related
            (['size guide', 'size chart', 'sizing', 'how to measure', 'what size'], 'size_guide'),
            (['care', 'clean', 'wash', 'maintenance', 'how to clean'], 'care'),
            (['authentic', 'genuine', 'real', 'fake', 'counterfeit'], 'authenticity'),
            (['warranty', 'guarantee', 'covered', 'warranty claim'], 'warranty'),
            
            # Gift & Special
            (['gift wrap', 'gift option', 'send as gift', 'gift receipt', 'gift message', 'as a gift'], 'gift'),
            (['subscription', 'subscribe', 'auto-delivery', 'recurring'], 'subscription'),
            
            # Security
            (['fraud', 'scam', 'suspicious', 'unauthorized', 'hacked', 'phishing'], 'fraud'),
            (['security', 'secure', 'privacy', 'safe', 'protect'], 'security'),
            
            # Support
            (['feedback', 'leave feedback', 'write review', 'leave a review'], 'feedback'),
            (['contact', 'support', 'customer service', 'speak to someone', 'call'], 'contact'),
        ]
        
        # Check each mapping in order
        for keywords, faq_key in faq_keyword_mappings:
            for keyword in keywords:
                if keyword in query_lower:
                    if faq_key in self.faq_responses:
                        return self.faq_responses[faq_key]
                    break
        
        # Default general help response
        return self.faq_responses.get('general', 
            "I'm here to help! You can ask me about products, returns, shipping, "
            "order tracking, payment methods, warranties, or contact information."
        )
    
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
                # Use filtered search (BM25 for backward compatibility)
                products = bm25_search_with_filters(
                    self.client,
                    query=search_keywords,
                    min_price=min_price,
                    max_price=max_price,
                    min_rating=min_rating,
                    category=category,
                    limit=self.search_limit
                )
            else:
                # Use basic search (BM25 for backward compatibility)
                products = bm25_search_products(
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
