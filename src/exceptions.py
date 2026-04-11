"""
Custom exceptions for the RAG system.
Provides specific error types for better error handling and debugging.
"""


class RAGSystemError(Exception):
    """Base exception for RAG system errors."""
    
    def __init__(self, message: str, details: dict = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}
    
    def to_dict(self) -> dict:
        """Convert exception to dictionary for logging/response."""
        return {
            'error_type': self.__class__.__name__,
            'message': self.message,
            'details': self.details
        }


class WeaviateConnectionError(RAGSystemError):
    """Raised when Weaviate connection fails."""
    
    def __init__(self, message: str = "Failed to connect to Weaviate", details: dict = None):
        super().__init__(message, details)


class SearchError(RAGSystemError):
    """Raised when a search operation fails."""
    
    def __init__(self, message: str = "Search operation failed", search_type: str = None, details: dict = None):
        self.search_type = search_type
        details = details or {}
        details['search_type'] = search_type
        super().__init__(message, details)


class LLMError(RAGSystemError):
    """Raised when LLM operations fail."""
    pass


class LLMConnectionError(LLMError):
    """Raised when LLM API connection fails."""
    
    def __init__(self, message: str = "Failed to connect to LLM API", details: dict = None):
        super().__init__(message, details)


class LLMResponseError(LLMError):
    """Raised when LLM returns invalid response."""
    
    def __init__(self, message: str = "Invalid LLM response", details: dict = None):
        super().__init__(message, details)


class LLMRateLimitError(LLMError):
    """Raised when LLM rate limit is exceeded."""
    
    def __init__(self, message: str = "LLM rate limit exceeded", retry_after: int = None, details: dict = None):
        self.retry_after = retry_after
        details = details or {}
        details['retry_after'] = retry_after
        super().__init__(message, details)


class QueryProcessingError(RAGSystemError):
    """Raised when query processing fails."""
    
    def __init__(self, message: str = "Query processing failed", query_type: str = None, details: dict = None):
        self.query_type = query_type
        details = details or {}
        details['query_type'] = query_type
        super().__init__(message, details)


class ValidationError(RAGSystemError):
    """Raised when input validation fails."""
    
    def __init__(self, message: str = "Validation failed", field: str = None, details: dict = None):
        self.field = field
        details = details or {}
        details['field'] = field
        super().__init__(message, details)


class ConfigurationError(RAGSystemError):
    """Raised when configuration is invalid."""
    
    def __init__(self, message: str = "Configuration error", config_key: str = None, details: dict = None):
        self.config_key = config_key
        details = details or {}
        details['config_key'] = config_key
        super().__init__(message, details)


class DataLoadingError(RAGSystemError):
    """Raised when data loading fails."""
    
    def __init__(self, message: str = "Data loading failed", source: str = None, details: dict = None):
        self.source = source
        details = details or {}
        details['source'] = source
        super().__init__(message, details)


class NoResultsError(RAGSystemError):
    """Raised when no results are found (not necessarily an error)."""
    
    def __init__(self, message: str = "No results found", query: str = None, details: dict = None):
        self.query = query
        details = details or {}
        details['query'] = query
        super().__init__(message, details)


# ================================================================
# Helper Functions for Error Handling
# ================================================================

def create_error_response(
    error: Exception,
    query_info: dict = None,
    include_traceback: bool = False
) -> dict:
    """
    Create a standardized error response dictionary.
    
    Args:
        error: The exception that occurred
        query_info: Optional query parameters
        include_traceback: Whether to include stack trace (debug only)
        
    Returns:
        Dictionary with error response format
    """
    import traceback
    
    if isinstance(error, RAGSystemError):
        error_dict = error.to_dict()
    else:
        error_dict = {
            'error_type': type(error).__name__,
            'message': str(error),
            'details': {}
        }
    
    response = {
        'type': 'error',
        'response': _get_user_friendly_message(error),
        'products': [],
        'context': '',
        'query_info': query_info or {},
        'tokens_used': 0,
        'error_details': error_dict
    }
    
    if include_traceback:
        response['traceback'] = traceback.format_exc()
    
    return response


def _get_user_friendly_message(error: Exception) -> str:
    """
    Convert exception to user-friendly message.
    
    Args:
        error: The exception
        
    Returns:
        User-friendly error message
    """
    if isinstance(error, WeaviateConnectionError):
        return "I'm having trouble connecting to the database. Please try again in a moment."
    
    if isinstance(error, LLMConnectionError):
        return "I'm having trouble generating a response. Let me show you the results directly."
    
    if isinstance(error, LLMRateLimitError):
        return "I'm a bit busy right now. Please wait a moment and try again."
    
    if isinstance(error, SearchError):
        return f"I encountered an issue while searching. Please try rephrasing your question."
    
    if isinstance(error, ValidationError):
        return f"I couldn't understand your request. {error.message}"
    
    if isinstance(error, NoResultsError):
        return "I couldn't find any matching results. Try different search terms."
    
    if isinstance(error, QueryProcessingError):
        return "I had trouble processing your question. Could you rephrase it?"
    
    # Default message
    return "Something went wrong. Please try again or rephrase your question."


def handle_with_retry(
    func,
    max_retries: int = 3,
    retry_delay: float = 1.0,
    retry_exceptions: tuple = (ConnectionError, TimeoutError),
    logger=None
):
    """
    Decorator factory for retry logic.
    
    Args:
        func: Function to wrap
        max_retries: Maximum number of retries
        retry_delay: Delay between retries (seconds)
        retry_exceptions: Exception types to retry on
        logger: Optional logger instance
        
    Returns:
        Wrapped function with retry logic
    """
    import time
    import functools
    
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        last_exception = None
        
        for attempt in range(max_retries + 1):
            try:
                return func(*args, **kwargs)
            except retry_exceptions as e:
                last_exception = e
                if attempt < max_retries:
                    if logger:
                        logger.warning(
                            f"Attempt {attempt + 1}/{max_retries + 1} failed: {e}. "
                            f"Retrying in {retry_delay}s..."
                        )
                    time.sleep(retry_delay)
                    retry_delay *= 2  # Exponential backoff
        
        raise last_exception
    
    return wrapper
