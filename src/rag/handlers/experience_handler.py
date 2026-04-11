"""
Experience Handler - Handles experience queries using review-first flow.

Handles all product attribute questions from reviews:
- Comfort, fit, sizing, durability, quality, material, style, etc.
"""
import logging
from typing import Dict, Any, Optional, List

from ..product_search import get_products_by_asins, rrf_search_products
from ..review_retriever import (
    search_reviews_for_experience,
    search_reviews_by_aspect_bm25,
    get_top_reviews
)
from ..context_generator import combine_context, estimate_token_count

logger = logging.getLogger(__name__)


class ExperienceHandler:
    """
    Handler for experience queries (covers all product attribute questions).
    Uses REVIEW-FIRST flow (BM25 search on reviews, then fetch products).
    """
    
    def __init__(
        self,
        client,
        llm_client=None,
        use_llm: bool = True,
        max_products: int = 3,
        max_reviews_per_product: int = 5,
        min_rating_default: float = 3.5,
        search_limit: int = 10
    ):
        """
        Initialize experience handler.
        
        Args:
            client: Weaviate client
            llm_client: Optional LLM client for generating responses
            use_llm: Whether to use LLM for response generation
            max_products: Maximum products to return
            max_reviews_per_product: Maximum reviews per product
            min_rating_default: Default minimum rating
            search_limit: Number of products to retrieve
        """
        self.client = client
        self.llm_client = llm_client
        self.use_llm = use_llm and llm_client is not None
        self.max_products = max_products
        self.max_reviews_per_product = max_reviews_per_product
        self.min_rating_default = min_rating_default
        self.search_limit = search_limit
    
    def handle(
        self,
        query: str,
        query_type: str,
        params: Dict[str, Any],
        conversation_history: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Handle experience query using review-first flow.
        
        Args:
            query: User query
            query_type: 'experience' (covers all attribute questions)
            params: Parsed query parameters
            conversation_history: Optional conversation history
            
        Returns:
            Response dictionary with reviews, products, and response
        """
        logger.info(f"Experience handler processing {query_type} query: '{query[:50]}'")
        
        try:
            detected_aspect = params.get('detected_aspect')
            search_keywords = params.get('search_keywords', query)
            
            # Step 1: Search reviews with BM25
            # Use aspect-specific search if a specific aspect is detected
            if detected_aspect:
                reviews, unique_asins = search_reviews_by_aspect_bm25(
                    client=self.client,
                    aspect=detected_aspect,
                    additional_query=search_keywords,
                    limit=15,
                    min_rating=params.get('min_rating')
                )
            else:
                reviews, unique_asins = search_reviews_for_experience(
                    client=self.client,
                    query=search_keywords,
                    limit=15,
                    min_rating=params.get('min_rating')
                )
            
            logger.info(f"Found {len(reviews)} reviews from {len(unique_asins)} products")
            
            # Step 2: If no reviews, fall back to product search
            if not reviews:
                logger.info("No reviews found, falling back to product search")
                return self._fallback_to_product_search(query, params)
            
            # Step 3: Fetch product details
            products = get_products_by_asins(
                client=self.client,
                parent_asins=unique_asins[:self.max_products + 2]
            )
            
            if not products:
                logger.warning("Reviews found but no matching products")
                return self._fallback_to_product_search(query, params)
            
            # Step 4: Organize reviews by product
            reviews_by_product = {}
            for review in reviews:
                asin = review.get('parent_asin')
                if asin not in reviews_by_product:
                    reviews_by_product[asin] = []
                if len(reviews_by_product[asin]) < self.max_reviews_per_product:
                    reviews_by_product[asin].append(review)
            
            # Step 5: Build context
            context = self._build_experience_context(
                query_type=query_type,
                detected_aspect=detected_aspect,
                products=products[:self.max_products],
                reviews_by_product=reviews_by_product,
                total_reviews=len(reviews)
            )
            
            # Step 6: Generate response
            if self.use_llm:
                llm_result = self._generate_llm_response(
                    query=query,
                    query_type=query_type,
                    detected_aspect=detected_aspect,
                    products=products[:self.max_products],
                    reviews=reviews[:10],
                    reviews_by_product=reviews_by_product,
                    conversation_history=conversation_history
                )
                response_text = llm_result['content']
                tokens_used = llm_result['tokens_used']
                model_used = llm_result.get('model', 'unknown')
            else:
                response_text = self._format_fallback_response(
                    query_type, detected_aspect, products, reviews_by_product
                )
                tokens_used = 0
                model_used = 'none'
            
            return {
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
        query: str,
        params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Fall back to product-first search when review search fails."""
        search_keywords = params.get('search_keywords', query)
        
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
                'response': "I couldn't find any products or reviews matching your query. Try different search terms.",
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
    
    def _build_experience_context(
        self,
        query_type: str,
        detected_aspect: Optional[str],
        products: List[Dict[str, Any]],
        reviews_by_product: Dict[str, List[Dict[str, Any]]],
        total_reviews: int
    ) -> str:
        """Build context optimized for experience/aspect queries."""
        context_parts = []
        
        # Header
        if query_type == 'aspect' and detected_aspect:
            context_parts.append(f"=== Customer Feedback on {detected_aspect.upper()} ===")
            context_parts.append(f"Found {total_reviews} relevant reviews mentioning {detected_aspect}.\n")
        else:
            context_parts.append("=== Customer Experiences ===")
            context_parts.append(f"Found {total_reviews} relevant customer reviews.\n")
        
        # Products with reviews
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
    
    def _generate_llm_response(
        self,
        query: str,
        query_type: str,
        detected_aspect: Optional[str],
        products: List[Dict[str, Any]],
        reviews: List[Dict[str, Any]],
        reviews_by_product: Dict[str, List[Dict[str, Any]]],
        conversation_history: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """Generate LLM response for experience queries."""
        from ...llm.prompt_templates import create_experience_prompt
        
        try:
            system_prompt, user_prompt = create_experience_prompt(
                query=query,
                query_type=query_type,
                detected_aspect=detected_aspect,
                products=products,
                reviews=reviews,
                reviews_by_product=reviews_by_product
            )
            
            llm_response = self.llm_client.generate_response(
                prompt=user_prompt,
                system_prompt=system_prompt,
                temperature=0.5,
                max_tokens=600
            )
            
            return {
                'content': llm_response['content'],
                'tokens_used': llm_response['usage']['total_tokens'],
                'model': llm_response['model']
            }
        except Exception as e:
            logger.warning(f"LLM experience response failed: {e}")
            return {
                'content': self._format_fallback_response(
                    query_type, detected_aspect, products, reviews_by_product
                ),
                'tokens_used': 0,
                'model': 'fallback'
            }
    
    def _format_fallback_response(
        self,
        query_type: str,
        detected_aspect: Optional[str],
        products: List[Dict[str, Any]],
        reviews_by_product: Dict[str, List[Dict[str, Any]]]
    ) -> str:
        """Format response without LLM (fallback)."""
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
