"""
LLM-based Query Router for RAG System.

This module provides a simplified, hybrid query routing approach:
1. Fast rule-based detection for simple patterns (greeting, thanks, goodbye)
2. LLM-based classification for complex/ambiguous queries

Query Types (14 categories):
- 'greeting': User greeting (hi, hello, what's up)
- 'thanks': Thank you message  
- 'goodbye': Farewell messages
- 'chitchat': Non-product conversations
- 'faq': General FAQ questions
- 'product': Product search/discovery
- 'experience': Product attribute questions from reviews (comfort, fit, durability, quality, etc.)
- 'comparison': Product comparison queries
- 'creative': Creative/outfit queries
- 'review_quality': Queries about helpful/top reviews
- 'recency': Queries about recent reviews
- 'follow_up': Context-dependent queries
- 'out_of_scope': Products not in Clothing/Shoes/Jewelry
- 'ambiguous': Unclear queries
"""
import logging
import re
from typing import Dict, Any, Optional, Tuple, List

# Import out-of-scope keywords from constants
try:
    from .constants import OUT_OF_SCOPE_KEYWORDS
except ImportError:
    from constants import OUT_OF_SCOPE_KEYWORDS

# Module logger
logger = logging.getLogger(__name__)


# =============================================================================
# SIMPLE PATTERN MATCHING (for fast, obvious cases)
# =============================================================================

# Greeting patterns (exact match for speed)
GREETING_PATTERNS = {
    'hi', 'hello', 'hey', 'hiya', 'howdy', 'yo', 'sup',
    "what's up", 'whats up', 'wassup',
    'how are you', "how's it going", 'hows it going',
    'good morning', 'good afternoon', 'good evening',
    'morning', 'afternoon', 'evening', 'greetings',
}

# Thanks patterns
THANKS_PATTERNS = {
    'thanks', 'thank you', 'thx', 'ty', 'thankyou',
    'appreciate it', 'cheers', 'much appreciated',
    'thanks so much', 'thank you so much',
}

# Goodbye patterns
GOODBYE_PATTERNS = {
    'bye', 'goodbye', 'good bye', 'see you', 'see ya', 'cya',
    'later', 'take care', 'gotta go', "i'm out", 'im out',
}

# Chitchat patterns (non-product small talk)
CHITCHAT_PATTERNS = {
    'ok', 'okay', 'sure', 'yes', 'no', 'maybe', 'alright',
    'cool', 'nice', 'great', 'awesome', 'got it', 'i see',
    'who are you', 'what are you', 'are you a bot',
    'what can you do', 'help',
}

# Recency keywords (time-focused review queries)
RECENCY_KEYWORDS = {
    'recent', 'latest', 'newest', 'new buyers', 'new customers',
    'this week', 'this month', 'this year', 'last week', 'last month',
    'recently', 'current', 'up-to-date', 'updated',
}

# Review quality keywords (not time-focused)
REVIEW_QUALITY_KEYWORDS = {
    'most helpful', 'top rated', 'best reviews', 'highest rated',
    'top reviews', 'helpful reviews', 'best rated', 'best reviewed',
    '5 star', '4 star', 'five star', 'four star',
}

# Comparison keywords
COMPARISON_KEYWORDS = {'vs', 'versus', 'compare', 'compared to', 'which is better'}

# In-scope keywords (fashion/clothing related) - to avoid false positives
IN_SCOPE_KEYWORDS = {
    'bag', 'case', 'sleeve', 'cover', 'strap', 'band', 'holder', 'pouch',
    'backpack', 'messenger', 'satchel', 'tote', 'purse', 'wallet',
    'clothes', 'clothing', 'shirt', 'pants', 'dress', 'jacket', 'shoes',
    'boots', 'sneakers', 'sandals', 'jewelry', 'watch', 'necklace', 'ring',
}


def _is_out_of_scope_query(query: str) -> bool:
    """
    Check if query is asking for products outside Clothing/Shoes/Jewelry.
    
    Returns True if the query is clearly about out-of-scope products.
    """
    import re
    query_lower = query.lower()
    
    # Check if any out-of-scope keyword is present AS A WHOLE WORD
    # This prevents false positives like "table" matching in "comfortable"
    out_of_scope_match = None
    for keyword in OUT_OF_SCOPE_KEYWORDS:
        # Use word boundary regex to match whole words only
        pattern = r'\b' + re.escape(keyword) + r'\b'
        if re.search(pattern, query_lower):
            out_of_scope_match = keyword
            break
    
    if not out_of_scope_match:
        return False
    
    # Check if an in-scope keyword is also present (e.g., "laptop bag", "phone case")
    # If so, it's likely a fashion accessory query, not out-of-scope
    for in_scope in IN_SCOPE_KEYWORDS:
        pattern = r'\b' + re.escape(in_scope) + r'\b'
        if re.search(pattern, query_lower):
            return False  # e.g., "laptop bag" is in scope
    
    # No in-scope keywords found - this is likely out-of-scope
    return True


def quick_pattern_match(query: str) -> Optional[Tuple[str, float]]:
    """
    Fast pattern matching for obvious query types.
    Returns None if no match (should use LLM).
    
    Args:
        query: User query string
        
    Returns:
        Tuple of (query_type, confidence) or None
    """
    query_lower = query.lower().strip()
    
    # Check for out-of-scope products first (electronics, furniture, etc.)
    if _is_out_of_scope_query(query_lower):
        return ('out_of_scope', 0.95)
    
    # Exact match checks (O(1) with sets)
    if query_lower in GREETING_PATTERNS:
        return ('greeting', 1.0)
    
    if query_lower in THANKS_PATTERNS:
        return ('thanks', 1.0)
    
    if query_lower in GOODBYE_PATTERNS:
        return ('goodbye', 1.0)
    
    if query_lower in CHITCHAT_PATTERNS:
        return ('chitchat', 1.0)
    
    # Check for standalone greeting/thanks/goodbye prefix WITHOUT additional content
    # If there's additional content after greeting, return None to use LLM for multi-intent
    if query_lower.startswith(('hi ', 'hello ', 'hey ')):
        # Check if there's substantial content after greeting
        remaining = query_lower.split(' ', 1)[1] if ' ' in query_lower else ''
        # If remaining is just punctuation or very short, it's still a greeting
        if len(remaining.strip('!?., ')) <= 2:
            return ('greeting', 0.95)
        # Otherwise, let LLM handle multi-intent (e.g., "Hi! Find me shoes")
        return None
    
    if query_lower.startswith(('thank', 'thx', 'ty ')):
        remaining = query_lower.split(' ', 1)[1] if ' ' in query_lower else ''
        if len(remaining.strip('!?., ')) <= 2:
            return ('thanks', 0.95)
        return None  # Multi-intent: "Thanks! Show me more"
    
    if query_lower.startswith(('bye', 'goodbye', 'see you')):
        return ('goodbye', 0.95)
    
    # Check for "hi there", "hello there" etc. (two-word greetings)
    if query_lower in {'hi there', 'hello there', 'hey there'}:
        return ('greeting', 1.0)
    
    # Check for recency queries (time-focused review requests)
    if any(kw in query_lower for kw in RECENCY_KEYWORDS):
        # Must also mention reviews/feedback/complaints/buyers/customers
        if any(term in query_lower for term in ['review', 'feedback', 'complaint', 'buyer', 'customer', 'say']):
            return ('recency', 0.90)
    
    # Check for review quality queries (not time-focused)
    if any(kw in query_lower for kw in REVIEW_QUALITY_KEYWORDS):
        return ('review_quality', 0.90)
    
    # Check for comparison queries (vs, compare, X or Y?)
    if any(kw in query_lower for kw in COMPARISON_KEYWORDS):
        return ('comparison', 0.90)
    # "X or Y?" pattern - choice question (not just "or" in middle of sentence)
    if re.search(r'\b\w+\s+or\s+\w+.*\?', query_lower):
        return ('comparison', 0.85)
    
    # No quick match - need LLM
    return None


class LLMQueryRouter:
    """
    Hybrid query router using fast rules + LLM fallback.
    Context-aware: uses conversation history for better understanding.
    """
    
    def __init__(self, llm_client=None, use_llm: bool = True):
        """
        Initialize the router.
        
        Args:
            llm_client: LLMClient instance for classification. If None and use_llm is True,
                        a new LLMClient will be created automatically.
            use_llm: Whether to use LLM for complex queries
        """
        # Auto-create LLM client if not provided and LLM usage is enabled
        if llm_client is None and use_llm:
            try:
                from ..llm.llm_client import LLMClient
                llm_client = LLMClient()
                logger.debug("Auto-created LLM client for query router")
            except Exception as e:
                logger.warning(f"Could not auto-create LLM client: {e}")
                llm_client = None
        
        self.llm_client = llm_client
        self.use_llm = use_llm and llm_client is not None
        
    def classify(self, query: str, conversation_history: list = None, force_llm: bool = False) -> Dict[str, Any]:
        """
        Classify a query using hybrid approach with context awareness.
        
        Args:
            query: User query string
            conversation_history: Optional list of previous conversation turns
                [{"role": "user"|"assistant", "content": "..."}]
            force_llm: If True, skip fast pattern matching and always use LLM.
                       Use this for benchmarking pure LLM classification.
            
        Returns:
            Classification result dict with query_type, confidence, resolved_query, etc.
        """
        # Step 1: Try fast pattern matching for simple queries (unless force_llm is True)
        if not force_llm:
            quick_result = quick_pattern_match(query)
            if quick_result:
                query_type, confidence = quick_result
                logger.debug(f"Quick match: '{query[:30]}' -> {query_type} ({confidence})")
                return {
                    'query_type': query_type,
                    'secondary_intent': None,  # Simple queries have no secondary intent
                    'confidence': confidence,
                    'refers_to_previous': False,
                    'resolved_query': query,
                    'continuation_context': {},
                    'detected_aspect': None,
                    'method': 'rule-based'
                }
        
        # Step 2: Check if this might need context (follow-up detection)
        needs_context = self._might_need_context(query)
        
        # Step 3: Use LLM for complex queries
        if self.use_llm and self.llm_client:
            try:
                # Pass history only if query seems to need context
                history_to_pass = conversation_history if needs_context else None
                result = self.llm_client.classify_query(query, conversation_history=history_to_pass)
                result['method'] = 'llm_with_context' if history_to_pass else 'llm'
                logger.debug(f"LLM classified: '{query[:30]}' -> {result['query_type']} ({result['confidence']})")
                return result
            except Exception as e:
                logger.warning(f"LLM classification failed: {e}")
                # Fall through to default
        
        # Step 4: Default fallback (basic heuristics)
        return self._fallback_classify(query)
    
    def _might_need_context(self, query: str) -> bool:
        """
        Check if query might need conversation context to understand.
        """
        query_lower = query.lower()
        
        # Follow-up signals
        follow_up_signals = [
            'what about', 'how about', 'show me more', 'more options',
            'cheaper', 'more expensive', 'similar', 'like that', 'like those',
            'the same', 'another', 'different', 'instead', 'other'
        ]
        if any(signal in query_lower for signal in follow_up_signals):
            return True
        
        # Pronoun signals that need resolution
        pronoun_patterns = [' it ', ' them ', ' they ', ' this ', ' that ', ' those ', ' these ']
        if any(p in f' {query_lower} ' for p in pronoun_patterns):
            return True
        
        # Starts with pronoun
        if query_lower.startswith(('it ', 'they ', 'that ', 'those ', 'these ')):
            return True
        
        # Short queries that might be follow-ups
        if len(query.split()) <= 3 and not quick_pattern_match(query):
            return True
        
        return False
    
    def _fallback_classify(self, query: str) -> Dict[str, Any]:
        """
        Fallback classification using simple heuristics.
        Used when LLM is unavailable.
        """
        query_lower = query.lower()
        
        # Detect if query starts with greeting/thanks (for multi-intent)
        secondary = self._detect_secondary_intent(query_lower)
        
        # Check for product-related keywords
        product_keywords = ['find', 'search', 'looking for', 'need', 'want', 'buy', 
                           'show me', 'recommend', 'suggest', 'shoes', 'dress', 'shirt']
        if any(kw in query_lower for kw in product_keywords):
            return {
                'query_type': 'product',
                'secondary_intent': secondary,
                'confidence': 0.7,
                'refers_to_previous': False,
                'resolved_query': query,
                'continuation_context': {},
                'detected_aspect': None,
                'method': 'fallback'
            }
        
        # Check for comparison keywords
        if any(kw in query_lower for kw in ['vs', 'versus', 'compare', 'or', 'better']):
            return {
                'query_type': 'comparison',
                'secondary_intent': secondary,
                'confidence': 0.7,
                'refers_to_previous': False,
                'resolved_query': query,
                'continuation_context': {},
                'detected_aspect': None,
                'method': 'fallback'
            }
        
        # Check for experience/review keywords
        if any(kw in query_lower for kw in ['comfortable', 'fit', 'quality', 'durable', 
                                             'worth', 'review', 'experience']):
            return {
                'query_type': 'experience',
                'secondary_intent': secondary,
                'confidence': 0.7,
                'refers_to_previous': False,
                'resolved_query': query,
                'continuation_context': {},
                'detected_aspect': self._detect_aspect(query_lower),
                'method': 'fallback'
            }
        
        # Check for FAQ keywords
        faq_keywords = ['return', 'shipping', 'track', 'payment', 'policy', 'refund']
        if any(kw in query_lower for kw in faq_keywords):
            return {
                'query_type': 'faq',
                'secondary_intent': secondary,
                'confidence': 0.8,
                'refers_to_previous': False,
                'resolved_query': query,
                'continuation_context': {},
                'detected_aspect': None,
                'method': 'fallback'
            }
        
        # Very short or unclear queries
        if len(query.strip()) < 3 or not query.strip().isalpha():
            return {
                'query_type': 'ambiguous',
                'secondary_intent': secondary,
                'confidence': 0.3,
                'refers_to_previous': False,
                'resolved_query': query,
                'continuation_context': {},
                'detected_aspect': None,
                'method': 'fallback'
            }
        
        # Default to product search
        return {
            'query_type': 'product',
            'secondary_intent': secondary,
            'confidence': 0.5,
            'refers_to_previous': False,
            'resolved_query': query,
            'continuation_context': {},
            'detected_aspect': None,
            'method': 'fallback'
        }
    
    def _detect_secondary_intent(self, query_lower: str) -> Optional[str]:
        """Detect if query starts with a greeting/thanks/goodbye (secondary intent)."""
        greeting_starters = ['hi ', 'hello ', 'hey ', 'hi!', 'hello!', 'hey!',
                            'hi,', 'hello,', 'hey,', 'good morning', 'good afternoon']
        thanks_starters = ['thanks ', 'thank you ', 'thx ', 'thanks!', 'thank you!',
                          'thanks,', 'thank you,']
        goodbye_starters = ['bye ', 'goodbye ', 'bye!', 'goodbye!']
        
        for starter in greeting_starters:
            if query_lower.startswith(starter):
                return 'greeting'
        for starter in thanks_starters:
            if query_lower.startswith(starter):
                return 'thanks'
        for starter in goodbye_starters:
            if query_lower.startswith(starter):
                return 'goodbye'
        return None
    
    def _detect_aspect(self, query_lower: str) -> Optional[str]:
        """Detect product aspect from query."""
        aspects = {
            'comfort': ['comfort', 'comfortable', 'comfy', 'cushion', 'soft'],
            'fit': ['fit', 'fits', 'size', 'sizing', 'tight', 'loose', 'snug'],
            'durability': ['durable', 'durability', 'lasting', 'sturdy', 'quality'],
            'style': ['style', 'stylish', 'look', 'design', 'fashion'],
            'value': ['value', 'worth', 'price', 'expensive', 'cheap'],
            'material': ['material', 'fabric', 'leather', 'cotton'],
        }
        
        for aspect, keywords in aspects.items():
            if any(kw in query_lower for kw in keywords):
                return aspect
        return None


# =============================================================================
# CONVENIENCE FUNCTIONS (for backward compatibility)
# =============================================================================

# Global router instance (initialized lazily)
_router_instance: Optional[LLMQueryRouter] = None


def get_router(llm_client=None) -> LLMQueryRouter:
    """Get or create the global router instance."""
    global _router_instance
    if _router_instance is None or llm_client is not None:
        _router_instance = LLMQueryRouter(llm_client=llm_client)
    return _router_instance


def detect_query_type(query: str, conversation_history: list = None) -> str:
    """
    Detect query type (backward compatible function).
    
    Args:
        query: User query string
        conversation_history: Optional conversation history for context
        
    Returns:
        Query type string
    """
    result = get_router().classify(query, conversation_history)
    return result['query_type']


def detect_query_type_with_confidence(query: str, conversation_history: list = None) -> Tuple[str, float]:
    """
    Detect query type with confidence (backward compatible).
    
    Args:
        query: User query string
        conversation_history: Optional conversation history for context
        
    Returns:
        Tuple of (query_type, confidence)
    """
    result = get_router().classify(query, conversation_history)
    return result['query_type'], result['confidence']


def classify_query_with_context(query: str, conversation_history: list = None) -> Dict[str, Any]:
    """
    Full classification with context resolution.
    
    Args:
        query: User query string
        conversation_history: Optional conversation history
        
    Returns:
        Complete classification result including resolved_query, refers_to_previous, etc.
    """
    return get_router().classify(query, conversation_history)


def is_greeting(query: str) -> bool:
    """Check if query is a greeting."""
    return detect_query_type(query) == 'greeting'


def is_thank_you(query: str) -> bool:
    """Check if query is a thank you."""
    return detect_query_type(query) == 'thanks'


def is_goodbye(query: str) -> bool:
    """Check if query is a goodbye."""
    return detect_query_type(query) == 'goodbye'


def is_non_product_query(query: str) -> bool:
    """Check if query is non-product (chitchat)."""
    return detect_query_type(query) in ('chitchat', 'greeting', 'thanks', 'goodbye')


def route_query(query: str, conversation_history: list = None) -> Tuple[str, Dict[str, Any]]:
    """
    Route query and return type with parameters.
    
    Args:
        query: User query string
        conversation_history: Optional conversation history
        
    Returns:
        Tuple of (query_type, parameters_dict)
    """
    result = get_router().classify(query, conversation_history)
    query_type = result.pop('query_type')
    return query_type, result


def initialize_router(llm_client) -> LLMQueryRouter:
    """
    Initialize the router with an LLM client.
    Call this at application startup.
    
    Args:
        llm_client: LLMClient instance
        
    Returns:
        Configured router instance
    """
    global _router_instance
    _router_instance = LLMQueryRouter(llm_client=llm_client, use_llm=True)
    logger.info("LLM Query Router initialized with context awareness")
    return _router_instance
