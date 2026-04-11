"""
Query router module for RAG system.
Routes queries between FAQ, product search, review search, and comparison.

Query Types (14 categories):
- 'greeting': User greeting (hi, hello, what's up)
- 'thanks': Thank you message
- 'goodbye': Farewell messages
- 'chitchat': Non-product conversations (who are you, ok, cool)
- 'faq': General FAQ questions (return policy, shipping, etc.)
- 'product': Product search/discovery
- 'experience': Product attribute questions from reviews (comfort, fit, durability, quality, etc.)
- 'comparison': Product comparison queries
- 'creative': Creative/outfit queries
- 'ambiguous': Unclear queries (low confidence)
- 'review_quality': Top reviews queries
- 'recency': Recent reviews queries
- 'follow_up': Context-dependent queries
- 'out_of_scope': Non-fashion product requests
"""
import logging
import re
import difflib
from typing import Dict, Any, Optional, Tuple, List

# Import centralized constants
from .constants import FAQ_KEYWORDS, ASPECT_KEYWORDS as ASPECT_KEYWORDS_CONST

# Module logger
logger = logging.getLogger(__name__)


# =============================================================================
# EXPANDED PATTERN LISTS FOR FUZZY MATCHING
# =============================================================================

# Greeting patterns (comprehensive)
GREETING_PATTERNS = [
    # Direct greetings
    'hi', 'hello', 'hey', 'hiya', 'howdy', 'greetings', 'hola',
    # Questions as greetings
    "what's up", 'whats up', 'wassup', 'sup', "what is up",
    "how are you", "how r u", "how're you", "how are u",
    "how's it going", "hows it going", "how is it going",
    "how do you do", "how ya doing", "how you doing",
    # Time-based
    'good morning', 'good afternoon', 'good evening', 'good day',
    'morning', 'afternoon', 'evening',
    # Casual
    'yo', 'heyy', 'heyyy', 'hii', 'hiii', 'hiiii',
    'anyone there', 'is anyone there', 'anybody there',
    'are you there', 'you there',
]

# Thanks patterns (comprehensive)
THANKS_PATTERNS = [
    'thank', 'thanks', 'thx', 'ty', 'thank you', 'thankyou',
    'appreciate', 'grateful', 'cheers', 'ta', 'much obliged',
    'thanks a lot', 'thanks so much', 'thank you so much',
    'thanks a bunch', 'many thanks', 'thanks mate',
]

# Goodbye patterns
GOODBYE_PATTERNS = [
    'bye', 'goodbye', 'good bye', 'see you', 'see ya', 'cya',
    'later', 'take care', 'have a good', 'have a nice',
    'gotta go', 'got to go', 'leaving', 'im out', "i'm out",
]

# Non-product signals (clearly NOT product searches)
NON_PRODUCT_SIGNALS = [
    # Questions about the bot
    'who are you', 'what are you', 'are you a bot', 'are you real',
    'are you human', 'what can you do', 'how do you work',
    # Chitchat
    'how was your day', 'nice weather', 'tell me a joke',
    'what time is it', "what's the time", 'bored',
    # Confirmations/reactions
    'ok', 'okay', 'sure', 'yes', 'no', 'maybe', 'alright',
    'cool', 'nice', 'great', 'awesome', 'got it', 'i see',
    'understood', 'makes sense', 'interesting', 'right',
]

# Product search keywords
PRODUCT_KEYWORDS = [
    'find', 'search', 'looking for', 'need', 'want', 'buy', 'purchase',
    'show me', 'recommend', 'suggest', 'best', 'cheap', 'affordable',
    'under', 'less than', 'within', 'budget'
]

# Experience-based question patterns (should search reviews)
EXPERIENCE_PATTERNS = [
    r'\b(?:is|are)\s+(?:it|they|these|this|the)\s+\w+\?',  # "is it comfortable?"
    r'\b(?:does|do)\s+(?:it|they|these|this|the)\s+\w+',  # "does it run small?"
    r'\bhow\s+(?:is|are|does|do)\s+(?:the|it|they)',  # "how is the fit?"
    r'\bwhat\s+(?:is|are)\s+(?:the|it|they)\s+(?:\w+\s+)?like',  # "what is the quality like?"
    r'\b(?:anyone|anybody)\s+(?:know|tried|used|bought)',  # "anyone tried this?"
    r'\bhas\s+anyone',  # "has anyone experienced..."
    r'\b(?:people|customers|reviewers?)\s+(?:say|think|feel)',  # "what do people say about..."
    r'\breal\s+(?:experience|review|opinion)',  # "real experience with..."
    r'\bhonest\s+(?:review|opinion)',  # "honest review of..."
    r'\bworth\s+(?:it|buying|the\s+(?:money|price))',  # "is it worth buying?"
    r'\b(?:true|actual)\s+to\s+size',  # "is it true to size?"
    r'\bruns?\s+(?:small|large|big|tight|loose)',  # "does it run small?"
    r'\bholds?\s+up',  # "does it hold up?"
    r'\blast\s+(?:long|well)',  # "does it last long?"
]

# Aspect keywords that indicate review-based queries
ASPECT_KEYWORDS = {
    'comfort': ['comfortable', 'comfy', 'cushion', 'support', 'soft', 'cozy', 'padded', 'arch support'],
    'fit': ['fit', 'fits', 'fitting', 'size', 'sizing', 'tight', 'loose', 'snug', 'roomy', 
            'true to size', 'runs small', 'runs large', 'runs big', 'narrow', 'wide'],
    'durability': ['durable', 'durability', 'lasting', 'sturdy', 'quality', 'well made', 
                   'falls apart', 'broke', 'worn out', 'holds up', 'long lasting'],
    'style': ['stylish', 'look', 'looks', 'beautiful', 'cute', 'elegant', 'fashion', 'pretty', 'ugly', 'design'],
    'value': ['value', 'worth', 'money', 'cheap', 'expensive', 'affordable', 'overpriced', 'bargain', 'deal'],
    'material': ['material', 'fabric', 'leather', 'cotton', 'synthetic', 'texture', 'thin', 'thick', 'breathable'],
    'color': ['color', 'colour', 'shade', 'faded', 'vibrant', 'dull', 'matches picture', 'as pictured'],
    'waterproof': ['waterproof', 'water resistant', 'water proof', 'rain', 'wet', 'moisture'],
    'warmth': ['warm', 'warmth', 'cold', 'winter', 'insulated', 'insulation', 'cozy', 'freezing'],
}

# Comparison keywords (separated by word boundary requirements)
COMPARISON_STRONG_KEYWORDS = [
    'compare', 'comparison', 'versus', 'vs', 'vs.',
    'difference', 'between', 'alternative'
]

# Keywords that need word boundary check to avoid false positives
# e.g., "or" in "comfortable" should NOT match
COMPARISON_WEAK_KEYWORDS = [
    'or', 'better', 'worse', 'which one', 'which is', 'which are', 'prefer'
]

# Review quality keywords (for helpful_vote queries)
REVIEW_QUALITY_KEYWORDS = [
    'helpful reviews', 'most helpful', 'best reviews',
    'highly rated reviews', 'top reviews', 'useful reviews',
    'helpful feedback', 'popular reviews'
]

# Recency keywords (for timestamp queries)
RECENCY_KEYWORDS = [
    'recent', 'recently', 'latest', 'newest', 'new reviews',
    'this month', 'this year', 'last week', 'last month',
    'fresh', 'updated', 'current'
]

# Creative/outfit keywords
CREATIVE_KEYWORDS = [
    'outfit', 'look', 'style', 'wear with', 'pair with', 'match with',
    'coordinate', 'fashion', 'dress up', 'dress down', 'casual', 'formal',
    'create a look', 'put together', 'combine'
]


def detect_query_type(query: str) -> str:
    """
    Detect the type of query for appropriate routing.
    
    Query types (in priority order):
    - 'greeting': User greeting (hi, hello, what's up)
    - 'thanks': Thank you message
    - 'goodbye': Farewell messages
    - 'chitchat': Non-product conversations
    - 'review_quality': Queries about helpful/top reviews
    - 'recency': Queries about recent reviews
    - 'comparison': Product comparison
    - 'experience': Product attribute questions from reviews (comfort, fit, durability, etc.)
    - 'creative': Creative/outfit queries
    - 'faq': General FAQ questions
    - 'product': Product search/discovery (default)
    - 'ambiguous': Unclear queries (low confidence)
    
    Args:
        query: User query string
    
    Returns:
        Query type string
    """
    # Use the confidence-based detection
    query_type, confidence = detect_query_type_with_confidence(query)
    logger.debug(f"Query type detected: {query_type} (confidence: {confidence:.2f})")
    return query_type


def is_review_quality_query(query: str) -> bool:
    """
    Check if query is asking about review quality (helpful_vote sorting).
    
    Examples:
    - "Show me products with most helpful reviews"
    - "Find items with top reviews"
    
    Args:
        query: User query string
    
    Returns:
        True if review quality query
    """
    query_lower = query.lower()
    return any(keyword in query_lower for keyword in REVIEW_QUALITY_KEYWORDS)


def is_recency_query(query: str) -> bool:
    """
    Check if query is asking about recent reviews (timestamp sorting).
    
    Examples:
    - "Show me recently reviewed products"
    - "Products with newest reviews"
    
    Args:
        query: User query string
    
    Returns:
        True if recency query
    """
    query_lower = query.lower()
    
    # Must have recency keyword AND some indication of reviews/products
    has_recency = any(keyword in query_lower for keyword in RECENCY_KEYWORDS)
    has_review_indicator = any(
        word in query_lower for word in 
        ['review', 'feedback', 'rating', 'product', 'item', 'comment']
    )
    
    return has_recency and has_review_indicator


def is_experience_query(query: str) -> bool:
    """
    Check if query is asking about customer experiences.
    
    These queries should search reviews for answers.
    
    Args:
        query: User query string
    
    Returns:
        True if experience-based query
    """
    query_lower = query.lower()
    
    # Check regex patterns
    for pattern in EXPERIENCE_PATTERNS:
        if re.search(pattern, query_lower):
            return True
    
    # Check for question words with experience indicators
    experience_indicators = [
        'experience', 'experiences', 'review', 'reviews',
        'feedback', 'opinion', 'opinions', 'think', 'feel',
        'actually', 'really', 'honestly', 'truth'
    ]
    
    question_words = ['is', 'are', 'does', 'do', 'has', 'have', 'will', 'would', 'can', 'could']
    
    has_question = any(query_lower.startswith(qw) or f' {qw} ' in query_lower for qw in question_words)
    has_indicator = any(ind in query_lower for ind in experience_indicators)
    
    if has_question and has_indicator:
        return True
    
    # Check for specific experience question patterns
    experience_phrases = [
        'what do people',
        'what do customers',
        'what are people',
        'how do people',
        'in your experience',
        'based on reviews',
        'according to reviews',
        'customers say',
        'people say',
        'reviewers say'
    ]
    
    return any(phrase in query_lower for phrase in experience_phrases)


def detect_aspect(query: str) -> Optional[str]:
    """
    Detect if query focuses on a specific product aspect.
    
    Args:
        query: User query string
    
    Returns:
        Aspect name or None
    """
    query_lower = query.lower()
    
    # Check each aspect category
    aspect_scores = {}
    
    for aspect, keywords in ASPECT_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in query_lower)
        if score > 0:
            aspect_scores[aspect] = score
    
    if aspect_scores:
        # Return the aspect with highest score
        return max(aspect_scores, key=aspect_scores.get)
    
    return None


def is_comparison_query(query: str) -> bool:
    """
    Check if query is asking for product comparison.
    
    Uses word boundaries to avoid false positives like:
    - "comfortable" → should NOT match "or"
    - "forever" → should NOT match "or"
    
    Args:
        query: User query string
    
    Returns:
        True if comparison query
    """
    query_lower = query.lower()
    
    # Strong comparison keywords (don't need word boundary check)
    if any(kw in query_lower for kw in COMPARISON_STRONG_KEYWORDS):
        return True
    
    # Weak keywords need word boundary check
    # e.g., "or" should NOT match "comfortable", "forever", "color"
    for keyword in COMPARISON_WEAK_KEYWORDS:
        # Use word boundary regex to avoid false positives
        pattern = r'\b' + re.escape(keyword) + r'\b'
        if re.search(pattern, query_lower):
            # Additional check: "or" needs context to be a comparison
            if keyword == 'or':
                # Pattern: "X or Y" where X and Y look like product/brand names
                # Must be "noun or noun" pattern, not "adjective or adjective"
                or_pattern = r'\b(\w+)\s+or\s+(\w+)\b'
                match = re.search(or_pattern, query_lower)
                if match:
                    # Check if it looks like a product comparison
                    # Skip common adjective combinations
                    skip_words = ['big', 'small', 'large', 'medium', 'good', 'bad', 
                                  'more', 'less', 'yes', 'no', 'not', 'and']
                    word1, word2 = match.groups()
                    if word1 not in skip_words and word2 not in skip_words:
                        return True
            else:
                return True
    
    # Pattern: "X vs Y" or "X versus Y" (explicit comparison)
    if re.search(r'\b\w+\s+(?:vs\.?|versus)\s+\w+', query_lower):
        return True
    
    # Pattern: "X or Y" - only if it looks like a comparison between products
    if re.search(r'\b(?:this|that|these|those)\s+or\s+(?:this|that|these|those)\b', query_lower):
        return True
    
    # Pattern: "product A or product B" - explicit product comparison
    if re.search(r'\b\w+\s+or\s+\w+\s+(?:is|are)\s+better', query_lower):
        return True
    
    # Pattern: "which ... better"
    if re.search(r'which\s+(?:\w+\s+)?(?:is|are)\s+better', query_lower):
        return True
    
    return False


def is_creative_query(query: str) -> bool:
    """
    Check if query is asking for creative/outfit suggestions.
    
    Args:
        query: User query string
    
    Returns:
        True if creative query
    """
    query_lower = query.lower()
    
    return any(kw in query_lower for kw in CREATIVE_KEYWORDS)


def extract_price_range(query: str) -> Tuple[Optional[float], Optional[float]]:
    """
    Extract price range from query.
    
    Args:
        query: User query string
    
    Returns:
        Tuple of (min_price, max_price)
    """
    query_lower = query.lower()
    min_price = None
    max_price = None
    
    # Pattern: "under $50", "less than $100"
    under_match = re.search(r'(?:under|less than|below)\s*\$?(\d+(?:\.\d{2})?)', query_lower)
    if under_match:
        max_price = float(under_match.group(1))
    
    # Pattern: "over $20", "more than $30", "above $25"
    over_match = re.search(r'(?:over|more than|above)\s*\$?(\d+(?:\.\d{2})?)', query_lower)
    if over_match:
        min_price = float(over_match.group(1))
    
    # Pattern: "between $20 and $50"
    between_match = re.search(r'between\s*\$?(\d+(?:\.\d{2})?)\s*(?:and|to|-)\s*\$?(\d+(?:\.\d{2})?)', query_lower)
    if between_match:
        min_price = float(between_match.group(1))
        max_price = float(between_match.group(2))
    
    # Pattern: "$20-$50" or "$20 to $50"
    range_match = re.search(r'\$?(\d+(?:\.\d{2})?)\s*(?:-|to)\s*\$?(\d+(?:\.\d{2})?)', query_lower)
    if range_match and not between_match:  # Avoid duplicate with between
        min_price = float(range_match.group(1))
        max_price = float(range_match.group(2))
    
    return min_price, max_price


def extract_rating_threshold(query: str) -> Optional[float]:
    """
    Extract minimum rating threshold from query.
    
    Args:
        query: User query string
    
    Returns:
        Minimum rating or None
    """
    query_lower = query.lower()
    
    # Pattern: "rating above 4", "4 stars or higher", "at least 4.5 stars"
    rating_patterns = [
        r'rating\s+(?:above|over)\s+(\d+(?:\.\d)?)',
        r'(\d+(?:\.\d)?)\s+stars?\s+(?:or\s+)?(?:higher|more|above)',
        r'at\s+least\s+(\d+(?:\.\d)?)\s+stars?',
        r'minimum\s+(?:rating\s+)?(\d+(?:\.\d)?)',
        r'(\d+(?:\.\d)?)\+\s+(?:star|rating)'
    ]
    
    for pattern in rating_patterns:
        match = re.search(pattern, query_lower)
        if match:
            rating = float(match.group(1))
            if 1.0 <= rating <= 5.0:
                return rating
    
    # Check for quality indicators
    if 'highly rated' in query_lower or 'top rated' in query_lower or 'best rated' in query_lower:
        return 4.5
    
    if 'good rating' in query_lower or 'well rated' in query_lower:
        return 4.0
    
    return None


def extract_category(query: str) -> Optional[str]:
    """
    Extract product category from query (not implemented - placeholder).
    
    Args:
        query: User query string
    
    Returns:
        Category name or None
    """
    # Could be extended with category mapping
    # For now, return None as we search across all categories
    return None


def extract_search_keywords(query: str) -> str:
    """
    Extract main search keywords by removing filter phrases.
    
    Args:
        query: User query string
    
    Returns:
        Cleaned search keywords
    """
    cleaned = query
    
    # Remove price phrases
    cleaned = re.sub(r'(?:under|less than|below|over|more than|above|between)\s*\$?\d+(?:\.\d{2})?(?:\s*(?:and|to|-)\s*\$?\d+(?:\.\d{2})?)?', '', cleaned, flags=re.IGNORECASE)
    
    # Remove rating phrases
    cleaned = re.sub(r'(?:rating|rated)\s+(?:above|over|at least)\s+\d+(?:\.\d)?', '', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'\d+(?:\.\d)?\s+stars?\s+(?:or\s+)?(?:higher|more|above)', '', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'at\s+least\s+\d+(?:\.\d)?\s+stars?', '', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'(?:highly|top|best|well)\s+rated', '', cleaned, flags=re.IGNORECASE)
    
    # Remove product search command words
    for keyword in PRODUCT_KEYWORDS:
        cleaned = re.sub(r'\b' + re.escape(keyword) + r'\b', '', cleaned, flags=re.IGNORECASE)
    
    # Clean up extra spaces
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    
    return cleaned if cleaned else query


def parse_query(query: str) -> Dict[str, Any]:
    """
    Parse user query and extract all parameters.
    
    Args:
        query: User query string
    
    Returns:
        Dictionary with parsed parameters including:
        - query_type: Type of query (product, experience, aspect, etc.)
        - original_query: Original query string
        - search_keywords: Cleaned search terms
        - min_price, max_price: Price filters
        - min_rating: Rating filter
        - category: Product category
        - detected_aspect: Aspect name if aspect query
        - is_experience_based: Whether to search reviews
        - comparison_products: Products to compare (if comparison query)
    """
    query_type = detect_query_type(query)
    
    min_price, max_price = extract_price_range(query)
    min_rating = extract_rating_threshold(query)
    category = extract_category(query)
    detected_aspect = detect_aspect(query)
    search_keywords = extract_search_keywords(query) if query_type in ['product', 'experience', 'comparison'] else None
    
    # Determine if reviews should be searched
    is_experience_based = query_type == 'experience' or detected_aspect is not None
    
    # Extract comparison products if comparison query
    comparison_products = None
    if query_type == 'comparison':
        comparison_products = extract_comparison_items(query)
    
    result = {
        'query_type': query_type,
        'original_query': query,
        'search_keywords': search_keywords,
        'min_price': min_price,
        'max_price': max_price,
        'min_rating': min_rating,
        'category': category,
        'detected_aspect': detected_aspect,
        'is_experience_based': is_experience_based,
        'comparison_products': comparison_products,
    }
    
    return result


def extract_comparison_items(query: str) -> List[str]:
    """
    Extract items being compared from a comparison query.
    
    Args:
        query: User query string
    
    Returns:
        List of items to compare
    """
    query_lower = query.lower()
    items = []
    
    # Pattern: "X vs Y" or "X versus Y"
    vs_match = re.search(r'(\w+(?:\s+\w+)*)\s+(?:vs\.?|versus)\s+(\w+(?:\s+\w+)*)', query_lower)
    if vs_match:
        items = [vs_match.group(1).strip(), vs_match.group(2).strip()]
    
    # Pattern: "X or Y"
    or_match = re.search(r'(\w+(?:\s+\w+)*)\s+or\s+(\w+(?:\s+\w+)*)', query_lower)
    if or_match and not items:
        items = [or_match.group(1).strip(), or_match.group(2).strip()]
    
    # Pattern: "compare X and Y"
    compare_match = re.search(r'compare\s+(\w+(?:\s+\w+)*)\s+(?:and|with|to)\s+(\w+(?:\s+\w+)*)', query_lower)
    if compare_match and not items:
        items = [compare_match.group(1).strip(), compare_match.group(2).strip()]
    
    # Clean up common words
    stop_words = ['the', 'a', 'an', 'this', 'that', 'these', 'those']
    cleaned_items = []
    for item in items:
        words = [w for w in item.split() if w not in stop_words]
        if words:
            cleaned_items.append(' '.join(words))
    
    return cleaned_items if cleaned_items else items


def route_query(query: str) -> Tuple[str, Dict[str, Any]]:
    """
    Route query and return type with parameters.
    
    Args:
        query: User query string
    
    Returns:
        Tuple of (query_type, parameters_dict)
    """
    parsed = parse_query(query)
    query_type = parsed['query_type']
    
    # Remove query_type from parameters
    params = {k: v for k, v in parsed.items() if k != 'query_type'}
    
    logger.debug(f"Query routed: '{query[:50]}{'...' if len(query) > 50 else ''}' -> type={query_type}")
    logger.debug(f"Extracted params: {params}")
    
    return query_type, params


# =============================================================================
# FUZZY MATCHING FUNCTIONS
# =============================================================================

def fuzzy_match(query: str, patterns: list, threshold: float = 0.75) -> Tuple[bool, float]:
    """
    Check if query fuzzy-matches any pattern.
    
    Args:
        query: User query (lowercase)
        patterns: List of patterns to match against
        threshold: Minimum similarity score (0-1)
        
    Returns:
        Tuple of (is_match, confidence_score)
    """
    query_clean = query.lower().strip()
    
    # Exact match first
    if query_clean in patterns:
        return True, 1.0
    
    # Check if query starts with pattern
    for pattern in patterns:
        if query_clean.startswith(pattern):
            return True, 0.95
        if pattern in query_clean and len(query_clean) < len(pattern) + 15:
            return True, 0.85
    
    # Fuzzy match for typos
    best_score = 0.0
    for pattern in patterns:
        score = difflib.SequenceMatcher(None, query_clean, pattern).ratio()
        if score > best_score:
            best_score = score
    
    return best_score >= threshold, best_score


def is_greeting(query: str) -> bool:
    """
    Check if query is a greeting (with fuzzy matching).
    
    Args:
        query: User query string
    
    Returns:
        True if greeting, False otherwise
    """
    is_match, _ = fuzzy_match(query, GREETING_PATTERNS, threshold=0.7)
    return is_match


def is_thank_you(query: str) -> bool:
    """
    Check if query is a thank you message (with fuzzy matching).
    
    Args:
        query: User query string
    
    Returns:
        True if thank you, False otherwise
    """
    is_match, _ = fuzzy_match(query, THANKS_PATTERNS, threshold=0.7)
    return is_match


def is_goodbye(query: str) -> bool:
    """
    Check if query is a goodbye message.
    
    Args:
        query: User query string
    
    Returns:
        True if goodbye, False otherwise
    """
    is_match, _ = fuzzy_match(query, GOODBYE_PATTERNS, threshold=0.7)
    return is_match


def is_non_product_query(query: str) -> bool:
    """
    Check if query is clearly NOT a product search (chitchat).
    
    Args:
        query: User query string
    
    Returns:
        True if non-product query, False otherwise
    """
    is_match, _ = fuzzy_match(query, NON_PRODUCT_SIGNALS, threshold=0.8)
    return is_match


def calculate_product_search_confidence(query: str) -> float:
    """
    Calculate confidence that this is a product search query.
    
    Returns:
        Confidence score 0.0 to 1.0
    """
    query_lower = query.lower()
    confidence = 0.5  # Start neutral
    
    # Strong product signals
    product_signals = [
        'find', 'show', 'search', 'looking for', 'need', 'want',
        'buy', 'purchase', 'shop', 'get me', 'recommend',
        'shoes', 'dress', 'shirt', 'pants', 'jacket', 'sneakers',
        'clothing', 'jewelry', 'watch', 'bag', 'boots', 'sandals',
        'under $', 'below $', 'around $', 'cheap', 'affordable',
        'best', 'top rated', 'popular', 'trending',
    ]
    
    # Count product signals
    signal_count = sum(1 for signal in product_signals if signal in query_lower)
    confidence += signal_count * 0.15
    
    # Price pattern is strong signal
    if re.search(r'\$\d+|\d+\s*dollars?|under \d+|below \d+', query_lower):
        confidence += 0.3
    
    # Very short queries without product words are likely not searches
    words = query_lower.split()
    if len(words) <= 2 and signal_count == 0:
        confidence -= 0.3
    
    # Questions starting with "what's", "how's" without product context
    if query_lower.startswith(("what's", "how's", "who's", "where's")) and signal_count == 0:
        confidence -= 0.2
    
    return max(0.0, min(1.0, confidence))


def detect_query_type_with_confidence(query: str) -> Tuple[str, float]:
    """
    Detect query type with confidence score.
    
    Returns:
        Tuple of (query_type, confidence)
    """
    query_lower = query.lower().strip()
    
    # 1. Check greeting (highest priority for social queries)
    is_greet, greet_conf = fuzzy_match(query_lower, GREETING_PATTERNS, threshold=0.7)
    if is_greet and greet_conf > 0.7:
        return 'greeting', greet_conf
    
    # 2. Check thanks
    is_thanks, thanks_conf = fuzzy_match(query_lower, THANKS_PATTERNS, threshold=0.7)
    if is_thanks and thanks_conf > 0.7:
        return 'thanks', thanks_conf
    
    # 3. Check goodbye
    is_bye, bye_conf = fuzzy_match(query_lower, GOODBYE_PATTERNS, threshold=0.7)
    if is_bye and bye_conf > 0.7:
        return 'goodbye', bye_conf
    
    # 4. Check creative BEFORE chitchat (so "create outfit" works)
    if is_creative_query(query_lower):
        return 'creative', 0.85
    
    # 5. Check non-product chitchat
    is_chitchat, chitchat_conf = fuzzy_match(query_lower, NON_PRODUCT_SIGNALS, threshold=0.8)
    if is_chitchat and chitchat_conf > 0.8:
        return 'chitchat', chitchat_conf
    
    # 6. Check review quality
    if is_review_quality_query(query_lower):
        return 'review_quality', 0.85
    
    # 7. Check recency
    if is_recency_query(query_lower):
        return 'recency', 0.85
    
    # 8. Check FAQ
    for category, keywords in FAQ_KEYWORDS.items():
        for keyword in keywords:
            if keyword in query_lower:
                return 'faq', 0.9
    
    # 9. Check comparison
    if is_comparison_query(query_lower):
        return 'comparison', 0.85
    
    # 10. Check experience
    if is_experience_query(query_lower):
        return 'experience', 0.8
    
    # 11. Check aspect
    detected_aspect = detect_aspect(query_lower)
    if detected_aspect and not any(kw in query_lower for kw in PRODUCT_KEYWORDS):
        return 'aspect', 0.8
    
    # 12. Default to product search - but calculate confidence
    product_conf = calculate_product_search_confidence(query_lower)
    
    # If confidence is too low, mark as ambiguous
    if product_conf < 0.4:
        return 'ambiguous', product_conf
    
    return 'product', product_conf


def get_query_intent(query: str) -> Dict[str, Any]:
    """
    Get comprehensive query intent analysis.
    
    Args:
        query: User query string
    
    Returns:
        Dictionary with intent analysis including:
        - is_greeting: Whether it's a greeting
        - is_thank_you: Whether it's a thank you
        - query_type: Detected query type
        - has_price_filter: Whether price filter present
        - has_rating_filter: Whether rating filter present
        - detected_aspect: Aspect name if aspect-focused
        - is_experience_based: Whether to search reviews
        - is_comparison: Whether it's a comparison query
        - is_creative: Whether it's a creative/outfit query
        - search_strategy: Recommended search strategy
    """
    query_type = detect_query_type(query)
    detected_aspect = detect_aspect(query)
    
    # Determine search strategy
    # NOTE: Reviews have NO vectorization, so we use BM25 only for review search
    if query_type == 'experience':
        # Review-first flow: Search reviews with BM25, then get products
        search_strategy = 'review_bm25_first'
    elif query_type == 'comparison':
        search_strategy = 'product_compare'
    elif query_type == 'creative':
        search_strategy = 'product_creative'
    elif query_type == 'product':
        # Product-first flow: Hybrid RRF search on products (BM25 + Vector)
        search_strategy = 'product_rrf'
    else:
        search_strategy = 'none'
    
    return {
        'is_greeting': is_greeting(query),
        'is_thank_you': is_thank_you(query),
        'query_type': query_type,
        'has_price_filter': extract_price_range(query) != (None, None),
        'has_rating_filter': extract_rating_threshold(query) is not None,
        'detected_aspect': detected_aspect,
        'is_experience_based': query_type == 'experience',
        'is_comparison': query_type == 'comparison',
        'is_creative': query_type == 'creative',
        'search_strategy': search_strategy,
    }


# ============================================================================
# Query Classification Helpers
# ============================================================================

def get_review_search_query(query: str, detected_aspect: Optional[str] = None) -> str:
    """
    Generate optimized query for review BM25 search.
    
    Transforms user query into a form that works better for
    BM25 keyword search on review text.
    
    NOTE: Reviews have no vectorization, so this generates keywords for BM25 search.
    
    Args:
        query: Original user query
        detected_aspect: Detected aspect name
    
    Returns:
        Optimized query for review BM25 search
    """
    query_lower = query.lower()
    
    # Remove question words and filler
    cleaned = re.sub(r'^(?:is|are|does|do|has|have|will|would|can|could)\s+(?:it|they|this|these|the)\s*', '', query_lower)
    cleaned = re.sub(r'\?$', '', cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    
    # If aspect detected, expand with related keywords for better BM25 recall
    if detected_aspect and detected_aspect in ASPECT_KEYWORDS:
        aspect_terms = ASPECT_KEYWORDS[detected_aspect][:5]  # Top 5 keywords
        if cleaned:
            cleaned = f"{cleaned} {' '.join(aspect_terms)}"
        else:
            cleaned = ' '.join(aspect_terms)
    
    return cleaned if cleaned else query


def get_aspect_keywords_for_bm25(aspect: str) -> List[str]:
    """
    Get expanded keywords for an aspect to use in BM25 search.
    
    Since reviews have no vectorization, we expand aspect terms
    into multiple keywords to improve BM25 recall.
    
    Args:
        aspect: Aspect name ('comfort', 'fit', 'durability', etc.)
    
    Returns:
        List of keywords for BM25 search
    """
    return ASPECT_KEYWORDS.get(aspect.lower(), [aspect.lower()])


def classify_query_complexity(query: str) -> str:
    """
    Classify query complexity for response generation.
    
    Args:
        query: User query string
    
    Returns:
        'simple', 'moderate', or 'complex'
    """
    query_lower = query.lower()
    
    # Complex: Multiple aspects, comparison, or detailed requirements
    complexity_indicators = 0
    
    # Check for multiple aspects
    aspects_found = sum(1 for aspect in ASPECT_KEYWORDS if any(kw in query_lower for kw in ASPECT_KEYWORDS[aspect][:3]))
    complexity_indicators += min(aspects_found, 2)
    
    # Check for price and rating filters
    if extract_price_range(query) != (None, None):
        complexity_indicators += 1
    if extract_rating_threshold(query) is not None:
        complexity_indicators += 1
    
    # Check for comparison
    if is_comparison_query(query):
        complexity_indicators += 2
    
    # Check query length (more words = likely more complex)
    word_count = len(query.split())
    if word_count > 15:
        complexity_indicators += 1
    elif word_count > 25:
        complexity_indicators += 2
    
    if complexity_indicators >= 4:
        return 'complex'
    elif complexity_indicators >= 2:
        return 'moderate'
    else:
        return 'simple'


def should_use_review_search(query: str) -> bool:
    """
    Determine if query should use review BM25 search.
    
    NOTE: Reviews have no vectorization, so this indicates whether to use
    BM25 keyword search on reviews instead of product search.
    
    Args:
        query: User query string
    
    Returns:
        True if review BM25 search is appropriate
    """
    query_type = detect_query_type(query)
    return query_type == 'experience' or is_experience_query(query)
