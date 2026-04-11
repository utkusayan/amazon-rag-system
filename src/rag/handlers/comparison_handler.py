"""
Comparison Handler - Handles product comparison queries.
"""
import logging
from typing import Dict, Any, Optional, List

from ..product_search import rrf_search_products
from ..review_retriever import get_top_reviews
from ..context_generator import estimate_token_count

logger = logging.getLogger(__name__)


class ComparisonHandler:
    """
    Handler for product comparison queries.
    Searches for multiple products and generates comparison response.
    """
    
    def __init__(
        self,
        client,
        llm_client=None,
        use_llm: bool = True,
        max_products: int = 4,
        max_reviews_per_product: int = 3,
        min_rating_default: float = 3.5
    ):
        """
        Initialize comparison handler.
        
        Args:
            client: Weaviate client
            llm_client: Optional LLM client
            use_llm: Whether to use LLM for responses
            max_products: Maximum products to compare
            max_reviews_per_product: Reviews per product
            min_rating_default: Default minimum rating
        """
        self.client = client
        self.llm_client = llm_client
        self.use_llm = use_llm and llm_client is not None
        self.max_products = max_products
        self.max_reviews_per_product = max_reviews_per_product
        self.min_rating_default = min_rating_default
    
    def handle(
        self,
        query: str,
        params: Dict[str, Any],
        conversation_history: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Handle comparison query.
        
        Args:
            query: User query
            params: Parsed query parameters
            conversation_history: Optional conversation history
            
        Returns:
            Response dictionary with compared products
        """
        logger.info(f"Comparison handler processing: '{query[:50]}'")
        
        try:
            search_keywords = params.get('search_keywords', query)
            
            # Search for products
            from config.config import SEARCH_CONFIG
            products = rrf_search_products(
                self.client,
                query=search_keywords,
                min_price=params.get('min_price'),
                max_price=params.get('max_price'),
                min_rating=params.get('min_rating'),
                k=SEARCH_CONFIG.get('rrf_k', 60),
                fetch_limit=SEARCH_CONFIG.get('rrf_fetch_limit', 100),
                final_limit=6  # Get more for comparison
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
            for product in products[:self.max_products]:
                parent_asin = product['parent_asin']
                reviews = get_top_reviews(
                    self.client,
                    parent_asin=parent_asin,
                    limit=self.max_reviews_per_product,
                    verified_only=True
                )
                reviews_by_product[parent_asin] = reviews
            
            # Generate response
            if self.use_llm:
                llm_result = self._generate_llm_response(
                    query=query,
                    products=products[:self.max_products],
                    reviews_by_product=reviews_by_product,
                    conversation_history=conversation_history
                )
                response_text = llm_result['content']
                tokens_used = llm_result['tokens_used']
                model_used = llm_result.get('model', 'unknown')
            else:
                response_text = self._format_fallback_response(
                    products[:self.max_products], reviews_by_product
                )
                tokens_used = 0
                model_used = 'none'
            
            context = self._build_comparison_context(
                products[:self.max_products], reviews_by_product
            )
            
            return {
                'type': 'comparison',
                'response': response_text,
                'products': products[:self.max_products],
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
    
    def _generate_llm_response(
        self,
        query: str,
        products: List[Dict[str, Any]],
        reviews_by_product: Dict[str, List[Dict[str, Any]]],
        conversation_history: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """Generate LLM response for comparison queries."""
        from ...llm.prompt_templates import create_comparison_prompt
        
        try:
            system_prompt, user_prompt = create_comparison_prompt(
                query=query,
                products=products,
                reviews_by_product=reviews_by_product
            )
            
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
            logger.warning(f"LLM comparison response failed: {e}")
            return {
                'content': self._format_fallback_response(products, reviews_by_product),
                'tokens_used': 0,
                'model': 'fallback'
            }
    
    def _format_fallback_response(
        self,
        products: List[Dict[str, Any]],
        reviews_by_product: Dict[str, List[Dict[str, Any]]]
    ) -> str:
        """Format comparison response without LLM."""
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
