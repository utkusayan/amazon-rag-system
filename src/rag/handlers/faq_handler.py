"""
FAQ Handler - Handles FAQ-type queries with static and LLM responses.
"""
import logging
from typing import Dict, Any, Optional

from ..constants import FAQ_RESPONSES

logger = logging.getLogger(__name__)


class FAQHandler:
    """
    Handler for FAQ queries (return policy, shipping, etc.)
    Supports both keyword-based fallback and LLM-generated responses.
    """
    
    def __init__(self, llm_client=None, use_llm: bool = True):
        """
        Initialize FAQ handler.
        
        Args:
            llm_client: Optional LLM client for generating responses
            use_llm: Whether to use LLM for response generation
        """
        self.llm_client = llm_client
        self.use_llm = use_llm and llm_client is not None
        self.faq_responses = FAQ_RESPONSES
    
    def handle(self, query: str) -> Dict[str, Any]:
        """
        Handle FAQ query.
        
        Args:
            query: User query
            
        Returns:
            Response dictionary with FAQ answer
        """
        logger.debug(f"FAQ handler processing: '{query[:50]}'")
        
        if self.use_llm:
            return self._handle_with_llm(query)
        else:
            return self._handle_with_keywords(query)
    
    def _handle_with_llm(self, query: str) -> Dict[str, Any]:
        """
        Generate FAQ response using LLM.
        
        Args:
            query: User query
            
        Returns:
            Response dictionary with LLM-generated answer
        """
        from ...llm.prompt_templates import create_faq_prompt
        
        # Build FAQ context for LLM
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
                'type': 'faq',
                'response': llm_response['content'],
                'products': [],
                'context': faq_context,
                'tokens_used': llm_response['usage']['total_tokens'],
                'model': llm_response['model']
            }
        except Exception as e:
            logger.warning(f"LLM FAQ generation failed: {e}, falling back to keywords")
            return self._handle_with_keywords(query)
    
    def _handle_with_keywords(self, query: str) -> Dict[str, Any]:
        """
        Handle FAQ with keyword matching (fallback).
        
        Args:
            query: User query
            
        Returns:
            Response dictionary with keyword-matched answer
        """
        response = self._match_keywords(query)
        
        return {
            'type': 'faq',
            'response': response,
            'products': [],
            'context': '',
            'tokens_used': 0,
            'model': 'keyword_fallback'
        }
    
    def _match_keywords(self, query: str) -> str:
        """
        Match query to FAQ response using keywords.
        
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
