"""
Input Validation Module for RAG System.
Provides validation functions for user queries and parameters.
"""
import re
import html
from typing import Tuple, Optional, Dict, Any, List

# Support both package-relative and direct imports
try:
    from ..exceptions import ValidationError
except ImportError:
    from exceptions import ValidationError


# ================================================================
# Constants
# ================================================================

# Maximum query length (characters)
MAX_QUERY_LENGTH = 1000

# Minimum query length (characters)
MIN_QUERY_LENGTH = 1

# Maximum price value
MAX_PRICE = 100000

# Minimum price value
MIN_PRICE = 0

# Maximum rating value
MAX_RATING = 5.0

# Minimum rating value
MIN_RATING = 0.0

# Patterns to block (potential injection/malicious content)
BLOCKED_PATTERNS = [
    r'<script.*?>.*?</script>',  # Script tags
    r'javascript:',               # JavaScript protocol
    r'on\w+\s*=',                 # Event handlers
    r'\{\{.*?\}\}',              # Template injection
    r'\$\{.*?\}',                # Template literals
]

# Characters that are suspicious in queries
SUSPICIOUS_CHARS = ['<', '>', '{', '}', '`', '$']


# ================================================================
# Query Validation
# ================================================================

def validate_query(query: str) -> Tuple[str, bool, Optional[str]]:
    """
    Validate and sanitize user query.
    
    Args:
        query: Raw user input query
        
    Returns:
        Tuple of (sanitized_query, is_valid, error_message)
        
    Raises:
        ValidationError: If query is completely invalid
    """
    # Handle None or non-string input
    if query is None:
        return ('', False, 'Query cannot be empty')
    
    if not isinstance(query, str):
        try:
            query = str(query)
        except Exception:
            return ('', False, 'Query must be a string')
    
    # Strip whitespace
    query = query.strip()
    
    # Check minimum length
    if len(query) < MIN_QUERY_LENGTH:
        return ('', False, 'Query is too short. Please provide more details.')
    
    # Check maximum length
    if len(query) > MAX_QUERY_LENGTH:
        # Truncate instead of rejecting
        query = query[:MAX_QUERY_LENGTH]
        # Note: We truncate but allow it
    
    # Check for blocked patterns (security)
    for pattern in BLOCKED_PATTERNS:
        if re.search(pattern, query, re.IGNORECASE | re.DOTALL):
            return ('', False, 'Query contains invalid content')
    
    # Sanitize HTML entities
    query = html.escape(query)
    
    # Remove excessive whitespace
    query = re.sub(r'\s+', ' ', query)
    
    # Remove control characters
    query = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', query)
    
    return (query, True, None)


def sanitize_query(query: str) -> str:
    """
    Quick sanitization for queries (assumes basic validation passed).
    
    Args:
        query: User query to sanitize
        
    Returns:
        Sanitized query string
    """
    if not query:
        return ''
    
    # Strip and normalize whitespace
    query = ' '.join(query.split())
    
    # Basic HTML escape
    query = html.escape(query)
    
    return query


def is_potentially_malicious(query: str) -> bool:
    """
    Check if query contains potentially malicious content.
    
    Args:
        query: User query to check
        
    Returns:
        True if potentially malicious
    """
    if not query:
        return False
    
    # Check for blocked patterns
    for pattern in BLOCKED_PATTERNS:
        if re.search(pattern, query, re.IGNORECASE | re.DOTALL):
            return True
    
    # Check for suspicious characters
    suspicious_count = sum(1 for char in query if char in SUSPICIOUS_CHARS)
    if suspicious_count > 3:  # Too many suspicious characters
        return True
    
    return False


# ================================================================
# Parameter Validation
# ================================================================

def validate_price(
    value: Any,
    field_name: str = 'price',
    allow_none: bool = True
) -> Tuple[Optional[float], bool, Optional[str]]:
    """
    Validate price parameter.
    
    Args:
        value: Price value to validate
        field_name: Name of the field (for error messages)
        allow_none: Whether None is acceptable
        
    Returns:
        Tuple of (validated_value, is_valid, error_message)
    """
    if value is None:
        if allow_none:
            return (None, True, None)
        return (None, False, f'{field_name} is required')
    
    try:
        price = float(value)
    except (ValueError, TypeError):
        return (None, False, f'{field_name} must be a number')
    
    if price < MIN_PRICE:
        return (None, False, f'{field_name} cannot be negative')
    
    if price > MAX_PRICE:
        return (None, False, f'{field_name} exceeds maximum value')
    
    return (price, True, None)


def validate_rating(
    value: Any,
    field_name: str = 'rating',
    allow_none: bool = True
) -> Tuple[Optional[float], bool, Optional[str]]:
    """
    Validate rating parameter.
    
    Args:
        value: Rating value to validate
        field_name: Name of the field (for error messages)
        allow_none: Whether None is acceptable
        
    Returns:
        Tuple of (validated_value, is_valid, error_message)
    """
    if value is None:
        if allow_none:
            return (None, True, None)
        return (None, False, f'{field_name} is required')
    
    try:
        rating = float(value)
    except (ValueError, TypeError):
        return (None, False, f'{field_name} must be a number')
    
    if rating < MIN_RATING:
        return (MIN_RATING, True, None)  # Clamp to minimum
    
    if rating > MAX_RATING:
        return (MAX_RATING, True, None)  # Clamp to maximum
    
    return (rating, True, None)


def validate_limit(
    value: Any,
    field_name: str = 'limit',
    default: int = 10,
    min_val: int = 1,
    max_val: int = 100
) -> Tuple[int, bool, Optional[str]]:
    """
    Validate limit/count parameter.
    
    Args:
        value: Limit value to validate
        field_name: Name of the field (for error messages)
        default: Default value if None
        min_val: Minimum allowed value
        max_val: Maximum allowed value
        
    Returns:
        Tuple of (validated_value, is_valid, error_message)
    """
    if value is None:
        return (default, True, None)
    
    try:
        limit = int(value)
    except (ValueError, TypeError):
        return (default, False, f'{field_name} must be an integer')
    
    if limit < min_val:
        return (min_val, True, None)  # Clamp to minimum
    
    if limit > max_val:
        return (max_val, True, None)  # Clamp to maximum
    
    return (limit, True, None)


def validate_asin(asin: str) -> Tuple[str, bool, Optional[str]]:
    """
    Validate Amazon ASIN format.
    
    ASINs are 10 characters, alphanumeric (usually start with B0).
    
    Args:
        asin: ASIN to validate
        
    Returns:
        Tuple of (validated_asin, is_valid, error_message)
    """
    if not asin:
        return ('', False, 'ASIN cannot be empty')
    
    if not isinstance(asin, str):
        return ('', False, 'ASIN must be a string')
    
    asin = asin.strip().upper()
    
    # ASIN pattern: 10 alphanumeric characters
    if not re.match(r'^[A-Z0-9]{10}$', asin):
        return ('', False, 'Invalid ASIN format (must be 10 alphanumeric characters)')
    
    return (asin, True, None)


# ================================================================
# Batch Validation
# ================================================================

def validate_search_params(params: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """
    Validate a dictionary of search parameters.
    
    Args:
        params: Dictionary of search parameters
        
    Returns:
        Tuple of (validated_params, list_of_warnings)
    """
    validated = {}
    warnings = []
    
    # Validate query/keywords
    if 'query' in params:
        query, is_valid, error = validate_query(params['query'])
        if is_valid:
            validated['query'] = query
        else:
            warnings.append(f"Query: {error}")
            validated['query'] = ''
    
    if 'search_keywords' in params:
        keywords, is_valid, error = validate_query(params['search_keywords'])
        if is_valid:
            validated['search_keywords'] = keywords
        else:
            warnings.append(f"Keywords: {error}")
            validated['search_keywords'] = ''
    
    # Validate prices
    if 'min_price' in params:
        price, is_valid, error = validate_price(params['min_price'], 'min_price')
        validated['min_price'] = price
        if not is_valid:
            warnings.append(error)
    
    if 'max_price' in params:
        price, is_valid, error = validate_price(params['max_price'], 'max_price')
        validated['max_price'] = price
        if not is_valid:
            warnings.append(error)
    
    # Validate rating
    if 'min_rating' in params:
        rating, is_valid, error = validate_rating(params['min_rating'], 'min_rating')
        validated['min_rating'] = rating
        if not is_valid:
            warnings.append(error)
    
    # Validate limit
    if 'limit' in params:
        limit, is_valid, error = validate_limit(params['limit'])
        validated['limit'] = limit
        if not is_valid:
            warnings.append(error)
    
    # Copy through other params unchanged
    for key, value in params.items():
        if key not in validated:
            validated[key] = value
    
    return (validated, warnings)


# ================================================================
# Input Sanitization Helpers
# ================================================================

def clean_text_for_display(text: str, max_length: int = None) -> str:
    """
    Clean text for safe display.
    
    Args:
        text: Text to clean
        max_length: Optional maximum length
        
    Returns:
        Cleaned text string
    """
    if not text:
        return ''
    
    # Escape HTML
    text = html.escape(text)
    
    # Normalize whitespace
    text = ' '.join(text.split())
    
    # Truncate if needed
    if max_length and len(text) > max_length:
        text = text[:max_length - 3] + '...'
    
    return text


def extract_safe_number(text: str) -> Optional[float]:
    """
    Safely extract a number from text.
    
    Args:
        text: Text that might contain a number
        
    Returns:
        Extracted number or None
    """
    if not text:
        return None
    
    # Find numbers in text (including decimals)
    match = re.search(r'\d+\.?\d*', str(text))
    if match:
        try:
            return float(match.group())
        except ValueError:
            pass
    
    return None
