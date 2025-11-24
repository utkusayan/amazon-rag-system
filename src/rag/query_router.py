"""
Query router module for RAG system.
Routes queries between FAQ and product search, extracts parameters.
"""
import re
from typing import Dict, Any, Optional, Tuple, List


# FAQ trigger keywords
FAQ_KEYWORDS = {
    'how': ['how to', 'how do i', 'how can i', 'how does'],
    'what': ['what is', 'what are', 'what does', 'what about'],
    'when': ['when can', 'when do', 'when should'],
    'where': ['where is', 'where can', 'where do'],
    'why': ['why is', 'why do', 'why should'],
    'policy': ['return policy', 'refund policy', 'shipping policy', 'warranty'],
    'help': ['help me', 'need help', 'can you help'],
    'general': ['tell me about', 'explain', 'information about']
}

# Product search keywords
PRODUCT_KEYWORDS = [
    'find', 'search', 'looking for', 'need', 'want', 'buy', 'purchase',
    'show me', 'recommend', 'suggest', 'best', 'cheap', 'affordable',
    'under', 'less than', 'within', 'budget'
]


def detect_query_type(query: str) -> str:
    """
    Detect whether query is FAQ or product search.
    
    Args:
        query: User query string
    
    Returns:
        'faq' or 'product'
    """
    query_lower = query.lower().strip()
    
    # Check for FAQ keywords
    for category, keywords in FAQ_KEYWORDS.items():
        for keyword in keywords:
            if keyword in query_lower:
                return 'faq'
    
    # Default to product search
    return 'product'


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
        Dictionary with parsed parameters
    """
    query_type = detect_query_type(query)
    
    min_price, max_price = extract_price_range(query)
    min_rating = extract_rating_threshold(query)
    category = extract_category(query)
    search_keywords = extract_search_keywords(query) if query_type == 'product' else None
    
    result = {
        'query_type': query_type,
        'original_query': query,
        'search_keywords': search_keywords,
        'min_price': min_price,
        'max_price': max_price,
        'min_rating': min_rating,
        'category': category,
    }
    
    return result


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
    
    return query_type, params


def is_greeting(query: str) -> bool:
    """
    Check if query is a greeting.
    
    Args:
        query: User query string
    
    Returns:
        True if greeting, False otherwise
    """
    query_lower = query.lower().strip()
    
    greetings = [
        'hi', 'hello', 'hey', 'greetings', 'good morning',
        'good afternoon', 'good evening', 'howdy', 'hola'
    ]
    
    return query_lower in greetings or any(query_lower.startswith(g) for g in greetings)


def is_thank_you(query: str) -> bool:
    """
    Check if query is a thank you message.
    
    Args:
        query: User query string
    
    Returns:
        True if thank you, False otherwise
    """
    query_lower = query.lower().strip()
    
    thanks_patterns = [
        'thank', 'thanks', 'thx', 'appreciate', 'grateful'
    ]
    
    return any(pattern in query_lower for pattern in thanks_patterns)


def get_query_intent(query: str) -> Dict[str, Any]:
    """
    Get comprehensive query intent analysis.
    
    Args:
        query: User query string
    
    Returns:
        Dictionary with intent analysis
    """
    return {
        'is_greeting': is_greeting(query),
        'is_thank_you': is_thank_you(query),
        'query_type': detect_query_type(query),
        'has_price_filter': extract_price_range(query) != (None, None),
        'has_rating_filter': extract_rating_threshold(query) is not None,
    }
